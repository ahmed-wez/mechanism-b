from itertools import combinations
from functools import lru_cache
from math import factorial
import json
import numpy as np
from gate import laws,TABLES,root,plans,problem

@lru_cache(None)
def counts(n,k):
    if k==1:return [(n,)]
    return [(i,*r) for i in range(n+1) for r in counts(n-i,k-1)]
def experiment(sites,n):
    codes=sum((1<<j)*TABLES[:,s].astype(int) for j,s in enumerate(sites))
    k=2**len(sites)
    rates=np.stack([laws[:,codes==i].sum(1) for i in range(k)],axis=1)
    ns=np.array(counts(n,k))
    mass=np.prod(rates[None,:,:]**ns[:,None,:],axis=2)
    coeff=np.array([factorial(n)/np.prod([factorial(int(q)) for q in row],dtype=float) for row in ns])
    mass=mass*coeff[:,None]/3
    assert np.allclose(mass.sum(0),1/3)
    return rates,mass
def welfare(mass,p,h,f):
    ps=mass@p.T; hs=mass@h.T; fp=mass@f.T
    pa=np.argmax(np.where(ps>=ps.max(1)[:,None]-1e-13,-fp,-np.inf),axis=1)
    ha=np.argmax(np.where(hs>=hs.max(1)[:,None]-1e-13,ps,-np.inf),axis=1)
    i=np.arange(len(mass))
    return dict(founder_h=ps[i,ha].sum(),founder_private=ps[i,pa].sum(),
                fp_h=fp[i,ha].sum(),fp_private=fp[i,pa].sum())
def main():
    p,h,f=plans(3,4)
    menu=[z for n in [1,2] for z in combinations(range(8),n)]
    rows=[]
    for sites in menu:
        for n in range(1,17):
            _,mass=experiment(sites,n)
            acc=mass.max(1).sum()
            rows.append(dict(sites=sites,n=n,cost=n*len(sites),accuracy=acc))
    designs={}
    for target in [0.7,0.8,0.9]:
        for size in [1,2]:
            filt=[r for r in rows if len(r['sites'])<=size and r['accuracy']>=target]
            if not filt:continue
            row=min(filt,key=lambda q:(q['cost'],-q['accuracy']))
            rates,mass=experiment(row['sites'],row['n'])
            designs[f'{target}-{size}']=dict(**row,**welfare(mass,p,h,f),
                       universal_minimum=problem(p,h,row['accuracy'])['gain'],rates=rates.tolist())
    (root/'designs.json').write_text(json.dumps(designs,indent=2)+'\n')
    print([(k,{a:b for a,b in v.items() if a!='rates'}) for k,v in designs.items()])
if __name__=='__main__':
    main()
