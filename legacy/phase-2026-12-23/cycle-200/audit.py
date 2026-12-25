"""Enumerate anonymous transition tables and design a minimax remeasurement priority."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
import numpy as np
from scipy.optimize import linprog
# Order of scope levels: public, restricted, original study only.
arms={'traditional':(116,[116,0,0],[72,37,7],44),'binary':(106,[90,0,16],[54,32,20],40),
      'tiered':(113,[75,22,16],[52,42,19],24)}
def tables(before,after,changed):
    for a in range(min(before[0],after[0])+1):
        for b in range(min(before[0]-a,after[1])+1):
            c=before[0]-a-b
            if c>after[2]:continue
            for d in range(min(before[1],after[0]-a)+1):
                # trace fixes the middle diagonal since lower right =
                # after[2] - c - (before[1]-d-e)
                rhs=sum(before)-changed-a-after[2]+c+before[1]-d
                if rhs%2:continue
                e=rhs//2;f=before[1]-d-e
                t=np.array([[a,b,c],[d,e,f],[after[0]-a-d,after[1]-b-e,after[2]-c-f]])
                if np.min(t)<0 or not np.array_equal(t.sum(axis=1),before):continue
                # The only reported moves to a broader level were study-only -> restricted.
                # Direction claims are imposed separately to test compatibility.
                yield t
def design(N,worlds,budget):
    # Predict discrepancies detected by sampling uniformly inside each group;
    # reviewer learns the contemporaneous scope perfectly in this counterfactual.
    R=worlds/N
    def lp(rates):
        res=linprog([0]*len(N)+[-1],A_ub=np.c_[-rates,np.ones(len(rates))],b_ub=np.zeros(len(rates)),
            A_eq=[[1]*len(N)+[0]],b_eq=[budget],bounds=[(0,int(n)) for n in N]+[(None,None)],method='highs')
        assert res.success
        return res.x[:-1],res.x[-1]
    plan,value=lp(R)
    return dict(budget=budget,expected_draws=plan.tolist(),guaranteed_expected_hits=value,
        uniform_expected_hits=float((worlds.sum(axis=1)*budget/N.sum()).min()),
        oracle_range=[float(v) for v in (min(lp(r[None,:])[1] for r in R),max(lp(r[None,:])[1] for r in R))])
def main():
    candidates=[list(tables(before,after,changed)) for n,before,after,changed in arms.values()]
    W=list(product(*candidates))
    direction=[w for w in W if all(t[1,0]+t[2,0]==0 for t in w)]
    three=[w for w in W if sum(int(np.tril(t,-1).sum()) for t in w)==3]
    assert direction and three and not any(all(t[1,0]+t[2,0]==0 for t in w) for w in three)
    assert W
    groups=[(i,j) for i,(_,b,_,_) in enumerate(arms.values()) for j,n in enumerate(b) if n]
    N=np.array([list(arms.values())[i][1][j] for i,j in groups])
    stale=np.array([[int(t[i][j,j+1:].sum()) for i,j in groups] for t in W])
    assert all(sum(int(t.sum()-t.trace()) for t in w)==108 for w in W)
    # For comparison a scope-only learner pools the same old scopes across three arms.
    pooled=np.stack([stale[:,[k for k,(_,jj) in enumerate(groups) if jj==j]].sum(axis=1) for j in range(3)],axis=1)
    pooled_N=np.array([sum(n for n,(_,jj) in zip(N,groups) if jj==j) for j in range(3)])
    result=dict(counts=dict(margins_and_changes=len(W),direction_only=len(direction),three_decisions_only=len(three),both=0),total_narrowing=sorted(set(stale.sum(axis=1).tolist())),tables=[[t.tolist() for t in w] for w in W],groups=groups,group_sizes=N.tolist(),
        downward_range=[stale.min(axis=0).tolist(),stale.max(axis=0).tolist()],
        designs=[dict(with_form=design(N,stale,b),scope_only=design(pooled_N,pooled,b)) for b in (1,50,150,250)],
        individual_final_not_public=[sum(int(t[0,1:].sum()) for t in w) for w in W])
    print('worlds',len(W),'counts',result['downward_range']);print(result['designs'])
    Path('audit.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
