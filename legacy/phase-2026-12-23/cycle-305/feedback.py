"""Successor design from service feedback about a persistent physical regime."""
from pathlib import Path
from functools import lru_cache
from fractions import Fraction
from itertools import product
from math import lcm
import json
import numpy as np
HERE=Path(__file__).resolve().parent
W=np.arange(256)
B=(W[:,None]>>np.arange(8))&1
REL=(W>>1)^((W&1)*127)
A=np.arange(128)
K=np.array([x.bit_count() for x in range(128)])
panels=[np.flatnonzero((W&m)==v) for m in range(256) if m.bit_count()==3 for v in np.unique(W&m)]

def train():
    stages=json.loads((HERE.parent/'cycle-288/results.json').read_text())['stages']
    logs=stages[1]['log']
    assert logs[:36]==stages[0]['log']
    mass=[]
    for batch in (logs[:36],logs[36:]):
        weights=np.ones(256,dtype=int)
        for mask,value in batch:
            if mask==255:weights[value]+=256
        mass.append(weights)
    scale=lcm(*(int(x.sum()) for x in mass))
    return np.array([w*(scale//int(w.sum())) for w in mass])

def physical(phase):
    terms=[[170,204,170&204,240],[240,170&240,204&240,204],[240,170&240,204&240,170&204&240]][phase]
    p=list(map(Fraction,['.50','.26','.16','.08']))
    law=[Fraction(0)]*256
    for a,b,h,flip in product(range(4),range(4),range(2),range(2)):
        if a==b:continue
        w=terms[a]^(terms[b] if h else 0)^(255 if flip else 0)
        law[w]+=p[a]*p[b]/(1-p[a])*[Fraction('.72'),Fraction('.28')][h]/2
    return np.array([float(x) for x in law])

def tensor(law):
    return np.array([[[[(law*((B[:,j]==answer)&(B[:,k]==value))).sum()
                       for value in (0,1)] for k in range(8)] for answer in (0,1)] for j in range(8)])

def run():
    fit=train()
    target=np.array([physical(0),physical(1)])
    future=[np.array([tensor(law) for law in pair]) for pair in [target,[target[0],physical(2)]]]
    tables=np.array([tensor(x) for x in fit])
    @lru_cache(None)
    def plan(a,b):
        mixed=a*tables[0]+b*tables[1]
        scores=mixed.max(axis=-1).sum(axis=(1,2))
        probe=int(scores.argmax())
        acts=mixed[probe].argmax(axis=-1)
        actual=np.array([[sum(tab[r,probe,y,k,acts[y,k]] for y in range(2) for k in range(8))
                          for r in range(2)] for tab in future])
        return int(scores[probe]),actual,probe,acts
    rows=[];programs={}
    for mode in ('no_result','count','one_read_or_count','identified'):
        totals={key:np.zeros(6) for key in ('beneficiary','research','reset')}
        conflicts=0; programs[mode]=[]
        for ids in panels:
            masks=127^A[:,None]^REL[ids]
            counts=K[masks]
            welfare=counts@fit[:,ids].sum(axis=0)
            if mode=='identified':
                # Known deployed action makes the attendance pattern equivalent to REL.
                # With any of three absolute site readings the entire old specimen is known.
                assert len(set(REL[ids]))==len(ids)
                results=np.broadcast_to(REL[ids],counts.shape)
            elif mode in ('count','one_read_or_count'):results=counts
            else:results=np.zeros_like(counts)
            def outcomes(a,reset=False,override=None):
                groups=results[a] if not reset else np.zeros(len(ids),int)
                if override is not None:groups=override
                value=0; held=np.zeros(2)
                for code in np.unique(groups):
                    ws=ids[groups==code]
                    totals_fit=fit[:,ws].sum(axis=1)
                    sc,act,_,_=plan(*map(int,totals_fit))
                    value+=sc
                    held+=act@target[:,ws].sum(axis=1)
                return value,held
            pay=np.full(128,outcomes(0)[0]) if mode not in ('count','one_read_or_count') else np.array([outcomes(a)[0] for a in A])
            read=-1;read_pay=-1
            if mode=='one_read_or_count':
                options=[outcomes(0,override=B[ids,k])[0] for k in range(8)]
                read=int(np.argmax(options));read_pay=options[read]
                pay=np.maximum(pay,read_pay)
            h=np.flatnonzero(welfare==max(welfare))
            p=np.flatnonzero(pay==max(pay))
            h=int(h[pay[h].argmax()]);p=int(p[welfare[p].argmax()])
            conflicts+=int(welfare[p]<welfare[h])
            programs[mode].append({})
            for key,a in [('beneficiary',h),('research',p),('reset',int(welfare.argmax()))]:
                use_read=read>=0 and pay[a]==read_pay and key!='reset'
                val,actual=outcomes(a,key=='reset',B[ids,read] if use_read else None)
                programs[mode][-1][key]=[a,read if use_read else -1]

                totals[key]+=np.array([welfare[a]/fit[0].sum(),val/float(fit[0].sum())**2,
                                       counts[a]@target[:,ids].sum(axis=0),*actual,int(a==p)])
        values={k:(v/np.array([112*7,112*8,112*7,112*8,112*8,448])).tolist() for k,v in totals.items()}
        rows.append(dict(mode=mode,conflict_panels=conflicts,values=values))
        print(mode,conflicts,values,flush=True)
    (HERE/'programs.json').write_text(json.dumps(programs)+'\n')
    (HERE/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':run()
