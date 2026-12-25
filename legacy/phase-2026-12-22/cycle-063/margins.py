"""Endogenous uptake and cumulative loss when recipients anticipate rare offers."""
from fractions import Fraction as F
import json

def main():
    v,T,s,rmin=F(2),F(3,2),F(1,2),F(1,16)
    epsilon=rmin*(v-T)/2
    costs=[v+epsilon,v-epsilon]   # cost per successful outside service
    def measure(r,cost):
        return 1-s*int((1-r)*v+r*T>cost)
    assert [measure(0,k) for k in costs]==[1,F(1,2)]
    assert all(measure(r,k)==1 for r in (rmin,2*rmin,4*rmin,1) for k in costs)
    rows=[]
    for t in (1,2,4,8):
        n,r=16**t,F(1,8**t)
        for beta in (1,2):
            D=s*r**beta
            rows.append(dict(generation=t,beta=beta,offers=int(n*r),
                             spoiled_baseline=str(n*(1-r)*D),uptake_bias=str(D)))
    return dict(indistinguishable=dict(tested_minimum=str(rmin),cost_per_success=list(map(str,costs)),
                                       unaudited_unmet=['1','1/2']),generations=rows)
if __name__=='__main__': print(json.dumps(main(),indent=2))
