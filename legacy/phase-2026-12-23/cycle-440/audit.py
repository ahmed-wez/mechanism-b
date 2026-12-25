"""Replay the selected programs by pairing realized histories with next-regime receipts."""
import json
from itertools import product
import numpy as np
from renewal import STAGES,pick,LIB,laws,TABLES,COST,HERE
from ecology import branch,results

rows=json.loads((HERE/'scientists.json').read_text())
for key,leaf in rows['leaves'].items():
    h=leaf['history']
    compatible=np.ones(256,bool)
    for i,v in h:compatible &= TABLES[:,i]==v
    q=laws@compatible;q/=q.sum()
    for t,(plans,R,H,fp) in enumerate(LIB):
        weights=leaf['policies'][t]['P']
        wealth=sum(v*R[int(j)] for j,v in weights.items())
        assert max(R@(q/wealth))<1+4e-7
        # Check the single-unit physical service and pooled regime returns.
        for idx in weights:
            i,lo,hi=plans[int(idx)]
            act=np.full(256,lo) if i<0 else np.where(TABLES[:,i],hi[1],lo[1])
            w=1+(TABLES[:,t]==act).astype(float)-COST*(i>=0)
            assert np.allclose(laws@w,R[int(idx)])
print('all saved private portfolios and constituent physical returns validated')
plansets=json.loads((HERE/'renewal_plans.json').read_text())
q=np.ones(3)/3
def evaluate(t,pl,A,owner):
    i,lo,hi=pl
    action=np.full(256,lo) if i<0 else np.where(TABLES[:,i],hi[1],lo[1])
    correct=(TABLES[:,t]==action)
    rewards=np.log(1+correct.astype(float)-COST*(i>=0))
    value=q@(laws@rewards)
    # Beneficiary and private agents see their own terminal receipt, not unchosen outcomes.
    for ans,right in product(range(1 if i<0 else 2),range(2)):
        seen=(correct==right)
        if i>=0:seen &= TABLES[:,i]==ans
        joint=((laws@seen)*q)@A
        if joint.sum()==0:continue
        for st in STAGES:
            future=st@joint
            j=pick(future,owner)
            value+=future[j,0]/8
    return value
for name,A in [('fixed',np.eye(3)),('cycle',np.roll(np.eye(3),1,axis=1)),
               ('independent',np.ones((3,3))/3)]:
    family=lambda obj,fb:plansets[str((name,obj,fb))]
    for obj in (0,1):
        v=np.mean([evaluate(t,p,A,obj) for t,p in enumerate(family(obj,True))])
        print(name,'direct private log return, objective',obj,v)
    gains=[]; gaps=[]
    for t,hplan in enumerate(family(1,True)):
        old=evaluate(t,family(0,False)[t],A,0)
        v=max(evaluate(t,p,A,0) for p in LIB[t][0] if p[0]==hplan[0])
        best=evaluate(t,family(0,True)[t],A,0)
        assert v<=best+1e-10
        gains.append(v-old);gaps.append(best-v)
    print(name,'H-selected first probe, full private override: delta vs myopic',
          np.round(gains,7),'mean loss vs foresight',np.mean(gaps))
pilot=rows['trees']['2_growth']
gross=results(pilot)[0]-results(None)[0]
print('two-probe full-pilot break-even fractional capital cost',-np.expm1(-gross))
