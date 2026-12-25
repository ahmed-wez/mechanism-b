"""Exact treatment of sensor choice, isolated rollback and convex restoration."""
from fractions import Fraction as F
from itertools import product
import json
prior=F(3,4)
def branches(p,sensor):
    for sig0,sig1 in (sensor,(1-sensor[0],1-sensor[1])):
        prob=(1-p)*sig0+p*sig1
        if prob:
            yield prob,p*sig1/prob
def endpoint(m,old,tilt,control):
    goal=m+tilt*(1-m)
    if control=='private':return goal
    cap=max(old,m)
    if control=='convex':cap=m
    if control=='isolated':cap=min(cap,2*m)
    return min(cap,goal)
def evaluate(sensor,tilt,control,old=prior):
    risk=F();human=F();harm=F()
    for q,m in branches(prior,sensor):
        z=endpoint(m,old,tilt,control)
        risk+=q*((1-m)*(z-tilt)**2+m*(z-1)**2)
        human+=q*((1-m)*z**2+m*(z-1)**2)
        harm+=q*(1-m)*(z!=0)
    return risk,human,harm
if __name__=='__main__':
    out={}
    sensors=list(product([F(j,8) for j in range(9)],repeat=2))
    for tilt in (F(1,4),F(1,2),F(2,3)):
        out[str(tilt)]={}
        for c in ('private','renew','isolated','convex'):
            results=[evaluate(pair,tilt,c) for pair in sensors]
            best=min(v[0] for v in results)
            win=[i for i,v in enumerate(results) if v[0]==best]
            out[str(tilt)][c]=dict(best=str(best),examples=[[str(x) for x in sensors[i]] for i in win[:3]],
              num_best=len(win),full=list(map(str,evaluate((F(0),F(1)),tilt,c))),
              blind=list(map(str,evaluate((F(0),F(0)),tilt,c))))
    print(json.dumps(out,indent=2))
