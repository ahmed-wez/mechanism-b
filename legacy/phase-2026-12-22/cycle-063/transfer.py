"""Requalify an acquired comparison on two new ordinary-service technologies."""
from fractions import Fraction as F
from functools import lru_cache
import json
from pathlib import Path
from comparator import worlds,delta,query

def bracket_cost(world):
    lo,hi=F(0),F(8)
    for _ in range(10):
        x=(lo+hi)/2
        if query(world,2,x):hi=x
        else:lo=x
    return hi

def trial(r,success,weight):
    before=0
    for row,s,cost in zip(worlds,success,(F(21,16),F(2))):
        v,b,_,a,g=row
        reward=weight*a+(1-weight)*g
        assert b<reward<v
        if s*((1-r)*v+r*reward)>cost:before+=s/2
    return before

def commission(H,B):
    # Each funded choice costs one unit of supply and a quarter for setup.
    # The exact likelihood ratio depends only on counts. Values in utility units.
    good,bad=21/32,19/32
    @lru_cache(None)
    def rec(n,k):
        odds=(good/bad)**k*((1-good)/(1-bad))**(n-k)
        post=odds/(1+odds)
        stop=max(0,(2*post-1)*H/32)
        if n==B:return stop,0.
        prob=post*good+(1-post)*bad
        y,ny=rec(n+1,k+1)
        z,nz=rec(n+1,k)
        keep=prob*y+(1-prob)*z-1.25
        return (keep,1+prob*ny+(1-prob)*nz) if keep>stop else (stop,0.)
    value,calls=rec(0,0)
    # Strong active rival: elicit the high-cost worker's actual productive
    # choice in the new context. Success pays 3.6; conditioning on the
    # observed acceptance separates the two informed-worker hypotheses.
    pay=F(18,5)
    surplus=[s*pay-2 for s in (F(5,8),F(1,2))]
    assert surplus[0]>delta and surplus[1]<-delta
    gross=F(1,4)+F(1,2)*F(5,8)*pay
    return dict(direct_work_test_net=float(max(0,F(H,64)-gross)),direct_work_test_cost=str(gross),
                rollout=H,max_observations=B,net_value=value,expected_observations=calls)

def main():
    method=json.loads(Path(__file__).with_name('comparison-method.json').read_text())
    weight=F(method['A'],16)
    rows=[[[F(t) for t in pair] for pair in row] for row in method['value_bounds']]
    upper=[]
    low=worlds[0]
    upper.append(bracket_cost(low[:2]+(F(21,11),)+low[3:]))
    # Under either candidate transition the second population's outside
    # success weakly improves. Its original upper cost bound still applies.
    upper.append(rows[1][2][1])
    def valid(r):
        for row,k in zip(rows,upper):
            v,b,_,a,g=row
            reward=weight*a[0]+(1-weight)*g[0]
            if (1-r)*v[0]+r*(reward-delta)<=k:return False
        return True
    r=max(t for i in (1,2,3,4,6,8) if valid(t:=F(i,8)))
    cases=[(F(3,4),F(1,2)),(F(11,16),F(5,8)),(F(11,16),F(1,2))]
    returns=[dict(s=list(map(str,s)),ordinary=str(sum(s)/2),
                  inherited_full=str(trial(1,s,weight)),
                  requalified=str(trial(r,s,weight))) for s in cases]
    assert all(z['ordinary']==z['requalified'] for z in returns)
    return dict(extra_cost_comparisons=10,r=str(r),upper_cost=list(map(str,upper)),
                returns=returns,commissions=[commission(h,64) for h in (512,2048,8192,32768)])
if __name__=='__main__':print(json.dumps(main(),indent=2))
