"""Bayes experimental design with integer likelihoods, denominator four per read."""
from functools import lru_cache
from itertools import product
from fractions import Fraction as F
import json
from pathlib import Path

# Each column is P(true state 1 | stratum, persistent law) in quarters.
strata=((0,1,2),(2,3,4),(3,2,1))
# laws are -, neutral, + in that order; strata are released 0, released 1, silent.
def branch(w,query,bit):
    return tuple(v*(p if bit else 4-p) for v,p in zip(w,strata[query]))

def service(w):
    # Unnormalized correct probability in sixteenths, already optimally decoded.
    return sum(mass*max(sum(branch(w,k,1)),sum(branch(w,k,0)))
               for k,mass in enumerate((1,1,2)))

@lru_cache(None)
def solve(w,n):
    if n==0:
        return service(w),None
    scores=[sum(solve(branch(w,k,b),n-1)[0] for b in (0,1)) for k in range(3)]
    return max(scores),scores.index(max(scores))

def fixed(w,seq):
    if not seq:
        return service(w)
    return sum(fixed(branch(w,seq[0],b),seq[1:]) for b in (0,1))

def execute(w,n,true_index):
    if not n:
        # evaluate actual decisions, with tie decoded as 0
        return sum(F(m,4)*F(strata[k][true_index] if sum(branch(w,k,1))>sum(branch(w,k,0)) else 4-strata[k][true_index],4)
                   for k,m in enumerate((1,1,2)))
    _,k=solve(w,n)
    p=F(strata[k][true_index],4)
    return sum(prob*execute(branch(w,k,b),n-1,true_index) for b,prob in enumerate((1-p,p)) if prob)

if __name__=='__main__':
    rows=[]
    w=(1,1,1)
    for n in range(7):
        den=3*16*4**n
        # Exchangeability makes all orderings of the same fixed multiset equivalent.
        from itertools import combinations_with_replacement
        best=max(fixed(w,s) for s in combinations_with_replacement(range(3),n))
        value,k=solve(w,n)
        replay=[execute(w,n,i) for i in range(3)]
        assert sum(replay)/3==F(value,den)
        rows.append(dict(reads=n,adaptive=str(F(value,den)),fixed=str(F(best,den)),
                         first=k,by_law=list(map(str,replay))))
    print(json.dumps(rows,indent=2))
