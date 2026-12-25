"""Enumerate deterministic continuation rules; independently reconstruct fitted external controls."""
from itertools import product
from fractions import Fraction as F
from collections import defaultdict
import json
from plasticity import MODES,PRIOR,A,operate,choose,oracle,experiments,fit,restore,evaluate

def exhaustive(w):
    best=-10**9;policies=0
    for k in A:
        matrix=defaultdict(lambda:[0]*len(A))
        for theta,p in zip(MODES,PRIOR):
            r,h=operate(theta,k,2)
            for m in (-2,2):
                for i,a in enumerate(A):
                    s,j=operate(theta,a,m)
                    matrix[r,m][i]+=p*(r+s-w*(h+j))
        for vals in product(*matrix.values()):
            best=max(best,sum(vals));policies+=1
    v=evaluate(oracle(w));assert v['cash']-w*v['loss']==F(best,12)
    return dict(enumerated=policies,optimal_score=F(best,12))

def test():
    for seed in (17,29,43,71):
        tape=experiments(seed,6000);g=fit(tape,1)
        first,internal=restore(json.loads(json.dumps(g)))
        stats=defaultdict(lambda:defaultdict(list))
        for k,r,h,m,l,s,j in tape[:3000]:
            stats[k,r,m][l].append((s,j))
        for key in internal:
            cells=stats[key]
            cash={a:F(sum(i for i,j in cells[a]),len(cells[a])) for a in A}
            loss={a:F(sum(j for i,j in cells[a]),len(cells[a])) for a in A}
            ext=choose({a:cash[a]-loss[a] for a in A})
            assert ext==internal[key]
            allowed=[a for a in A if loss[a]<=loss[ext]]
            assert cash[ext]==max(cash[a] for a in allowed)
    return dict(matched_seeds=4,private=exhaustive(0),human=exhaustive(1))
if __name__=='__main__':print(json.dumps(test(),default=str,indent=2))
