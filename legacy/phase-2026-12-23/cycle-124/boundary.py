"""Find the exact first slope on the finite policy value frontier using a Bellman support oracle."""
from fractions import Fraction as F
import json
from investigate import Planner

def boundary(horizon,prior):
    p,h,_=Planner().solve(horizon,prior)
    # Any policy with larger human value supplies a candidate crossing; double until found.
    w=F(1)
    for _ in range(20):
        pp,hh,_=Planner(weight=w).solve(horizon,prior)
        if hh>h:break
        w*=2
    else:raise ValueError('No competing higher-benefit policy found')
    it=0
    while True:
        it+=1
        threshold=(p-pp)/(hh-h)
        np_,nh,_=Planner(weight=threshold).solve(horizon,prior)
        excess=np_-p+threshold*(nh-h)
        assert excess>=0
        if not excess:
            assert nh>h
            return dict(threshold=str(threshold),value=float(threshold),iterations=it,
                        cash_jump=float(np_-p),benefit_jump=float(nh-h))
        pp,hh=np_,nh
if __name__=='__main__':
    print(json.dumps({str(n):boundary(n,F(1,2)) for n in (2,3,4,5,6)},indent=2))
