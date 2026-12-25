"""Sharp bounds for incremental usable evidence with arm-specific survey response."""
from fractions import Fraction as F
from itertools import product
import json
from scipy.optimize import linprog
from scipy.stats import beta

def analytic(p0,p1,d):
    common=max(0,p0+p1-1)
    return [-p0+(1-d)*common,p1-(1-d)*common]

def lp(p0,p1,d):
    types=[(0,0,0,0),(0,1,0,0),(0,1,0,1),(1,0,0,0),(1,0,1,0)]
    for a,b in [(0,0),(1,1),(0,d),(d,0),(1-d,1),(1,1-d)]:
        types.append((1,1,a,b))
    coef=[b-a for _,_,a,b in types]
    constraints=[[1]*len(types),[r[0] for r in types],[r[1] for r in types]]
    extrem=[]
    for sense in [1,-1]:
        fit=linprog([sense*k for k in coef],A_eq=constraints,b_eq=[1,p0,p1],method='highs')
        assert fit.success
        extrem.append(sense*fit.fun)
    return extrem

def interval(k,n):
    return float(beta.ppf(.0125,k,n-k+1)),float(beta.ppf(.9875,k+1,n-k))

def main():
    p0,p1=F(1064,1081),F(573,580)
    rows={}
    tested=0
    for a,b,d in product([0,.14,.5,.97,1],[0,.35,.5,.99,1],[0,.05,1]):
        assert max(abs(x-y) for x,y in zip(lp(a,b,d),analytic(a,b,d)))<1e-9
        tested+=1
    for d in [F(0),F(1,100),F(5,100),F(1)]:
        lo,hi=analytic(p0,p1,d)
        assert max(abs(x-float(y)) for x,y in zip(lp(float(p0),float(p1),float(d)),[lo,hi]))<1e-9
        rows[str(d)]=dict(low=float(lo),high=float(hi))
    i0,i1=interval(1064,1081),interval(573,580)
    extremes=[analytic(a,b,0) for a,b in product(i0,i1)]
    return dict(counts={'control':[1064,1081],'treatment':[573,580]},net_response=float(p1-p0),
                scaled_evidence_gain_bounds=rows,lp_grid_checks=tested,arm_intervals=[i0,i1],
                conservative_95pct_stable_quality_region=[min(v[0] for v in extremes),max(v[1] for v in extremes)])
if __name__=='__main__': print(json.dumps(main(),indent=2))
