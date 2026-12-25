"""Endogenous issuer participation under concurrent physical investigation."""
from pathlib import Path
from functools import lru_cache
from fractions import Fraction as F
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-288'))
from inheritance import Scientist,assay,exact_physical_weights
W=np.arange(256)
def solve(row,study):
    model=row['model'];a=Scientist()
    a.archive={w:(n-1)//256 for w,n in enumerate(model) if n>1}
    assert all(1+256*a.archive.get(w,0)==n for w,n in enumerate(model))
    tr=a.design();masks=[assay(tr,w)[1] for w in range(256)]
    leaves=sorted({(m,w&m) for w,m in enumerate(masks)})
    N=sum(model)
    @lru_cache(None)
    def pred(j,m,v):
        ws=[w for w in range(256) if w&m==v]
        mass=sum(model[w] for w in ws);score=0
        for k in range(8):
            ones=sum(model[w] for w in ws if ((w>>k)^(0 if j<0 else w>>j))&1)
            score+=max(ones,mass-ones)
        return mass,score
    @lru_cache(None)
    def outside(j,ma,va,mb,vb,budget):
        na,sa=pred(j,ma,va);nb,sb=pred(-1,mb,vb)
        value=na*sb+nb*sa
        if budget:
            for specimen in (0,1):
                m=mb if specimen else ma
                for bit in (1<<k for k in range(8)):
                    if m&bit:continue
                    if specimen:
                        pair=[outside(j,ma,va,mb|bit,vb|x,budget-1) for x in (0,bit)]
                    else:
                        pair=[outside(j,ma|bit,va|x,mb,vb,budget-1) for x in (0,bit)]
                    value=max(value,sum(pair))
        return value
    @lru_cache(None)
    def bservice(m,v,budget):
        n,s=pred(-1,m,v)
        if budget:
            for bit in (1<<k for k in range(8)):
                if not m&bit:s=max(s,bservice(m|bit,v,budget-1)+bservice(m|bit,v|bit,budget-1))
        return s
    results=[]
    for m,v in [(0,0),*leaves,(255,0)]:
        nb,_=pred(-1,m,v);B=bservice(m,v,2)
        for j in range(8):
            P=study['plans'][2*j];H=study['plans'][2*j+1]
            p=P['fit'][j]['raw_clients'];h=H['fit'][j]['raw_clients']
            assert p<=h
            O=outside(j,0,0,m,v,2)
            adv=F(nb*p+N*B-O,N*nb)
            gain=F(nb*h+N*B-O,N*nb)
            # The same side job payoff is available after every public report.
            lie=max(study['plans'][2*k]['fit'][j]['raw_clients'] for k in range(8) if k!=j)
            assert p>lie
            results.append(dict(mask=m,val=v,j=j,weight=nb,private_margin=str(adv),binding_margin=str(gain),
                        forgone= str(F(h-p,N)),self_correct=str(F(O,N*nb)),side_correct=str(F(B,nb))))
    return results
if __name__=='__main__':
    src=json.loads((HERE.parent/'cycle-296/results.json').read_text())
    studies=json.loads((HERE.parent/'cycle-298/results.json').read_text());out=[]
    for row,study in zip(src,studies):
        rows=solve(row,study);out.append(dict(n=row['n'],paid=row['paid'],rows=rows))
        for cond in ('fresh','partial','done'):
            rs=[r for r in rows if (r['mask']==0 if cond=='fresh' else r['mask']==255 if cond=='done' else 0<r['mask']<255)]
            den=sum(r['weight'] for r in rs)
            print(row['n'],row['paid'],cond,[round(sum(r['weight'] for r in rs if F(r[k])>0)/den,5) for k in ('private_margin','binding_margin')],flush=True)
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
