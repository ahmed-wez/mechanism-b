"""Independent reconstructions from published group sizes and rounded cell means."""
from fractions import Fraction as F
from itertools import permutations
import json
import numpy as np
from scipy.optimize import linprog
inputs={
 'principal':[(14,'11.64','1.93'),(8,'25.13','25.13'),(16,'18.75','36.19')],
 'third_party':[(29,'10.76','1.14'),(22,'27.36','27.36'),(2,'20','23.5')]}
def total(n,m):
    candidates=[z for z in range(n*120+1) if abs(F(z,n)-F(m))<=F(1,200)]
    assert len(candidates)==1
    return candidates[0]
def recover(rows):
    n=sum(k for k,_,_ in rows)
    c=[total(k,m) for k,m,_ in rows];a=[total(k,m) for k,_,m in rows]
    assert all((x-y)*d>=0 for x,y,d in zip(a,c,[-1,0,1]))
    sign_oracle=F(2*sum(max(x,y) for x,y in zip(a,c)),n)
    best=F(2*max(sum(c),sum(a)),n)
    return dict(counts=[k for k,_,_ in rows],control=c,abstain=a,principal_gain=F(2*(sum(a)-sum(c)),n),
                oracle_gain=sign_oracle-best)
def transport(weights):
    # Work in a common synthetic population of 38*53 units; no real person is paired.
    rows=np.array([14,8,16])*53;cols=np.array([29,22,2])*38
    A=np.r_[[[int(j//3==i) for j in range(9)] for i in range(3)],
            [[int(j%3==i) for j in range(9)] for i in range(3)]]
    output=[]
    for direction in [1,-1]:
        fit=linprog(direction*np.array(weights).flatten(),A_eq=A,b_eq=np.r_[rows,cols],bounds=(0,None),method='highs')
        assert fit.success
        tab=np.rint(fit.x).astype(int).reshape(3,3)
        assert np.array_equal(tab.sum(0),cols) and np.array_equal(tab.sum(1),rows)
        output.append(dict(probability=F(int((tab*weights).sum()),38*53),table=tab.tolist()))
    return output
def run():
    groups={k:recover(v) for k,v in inputs.items()}
    p,t=[g['principal_gain'] for g in groups.values()]
    different=transport(1-np.eye(3,dtype=int))
    reversal=np.zeros((3,3),int);reversal[2,0]=1
    cross=transport(reversal)
    # Analytic checks independent of the optimizer.
    assert different[0]['probability']==F(16,38)-F(2,53)
    assert cross[0]['probability']==max(0,F(16,38)+F(29,53)-1)
    assert cross[1]['probability']==min(F(16,38),F(29,53))
    return dict(groups=groups,interaction=p-t,mixture_threshold=-t/(p-t),
                different_sign=different,positive_to_negative=cross)
if __name__=='__main__':print(json.dumps(run(),default=str,indent=2))
