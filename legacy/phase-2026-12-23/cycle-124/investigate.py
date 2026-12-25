"""Bayesian finite-horizon simulator: a completed service both earns income and probes wiring."""
from fractions import Fraction as F
from functools import lru_cache
import json

ACT=(F(-1),F(-1,2),F(0),F(1,2),F(1))
def chance(a,theta):return F(9,10)-(a-theta)**2/5
def branches(p,a):
    if a=='reference':
        return [(p,F(1)),(1-p,F(0))]
    plus,minus=chance(a,1),chance(a,-1)
    success=p*plus+(1-p)*minus
    return [(success,p*plus/success),(1-success,p*(1-plus)/(1-success))]
def ret(p,a):return F(0) if a=='reference' else p*chance(a,1)+(1-p)*chance(a,-1)
# Benefit score relative to omission: one service job yields 1-(a-M)^2/4; omission yields zero.
def benefit(a,m):return F(0) if a=='reference' else 1-(a-m)**2/4

class Planner:
    def __init__(self,mode='optimal',weight=F(0),delivery=1):
        self.mode,self.weight,self.delivery=mode,weight,F(delivery)
        self.solve=lru_cache(None)(self._solve)
    def alternatives(self,n,p,m):
        pool=ACT if self.mode in ('service_only','myopic') else (*ACT,'reference')
        if self.mode=='no_inquiry':pool=(F(0),)
        out=[]
        for a in pool:
            cash=ret(p,a);human=benefit(a,m);cal=F(a=='reference')
            if n>1:
                for prob,post in branches(p,a):
                    if not prob:continue
                    # A lost handoff sends no signal about the case. The receiver still knows the prior.
                    for prob2,b in [(self.delivery,post),(1-self.delivery,p)]:
                        if not prob2:continue
                        nxt=self.solve(n-1,b)
                        f=prob*prob2
                        cash+=f*nxt[0];human+=f*nxt[1];cal+=f*nxt[2]
            out.append((a,cash,human,cal))
        return out
    def choice(self,n,p,m):
        alternatives=self.alternatives(n,p,m)
        if self.mode=='myopic':
            return max(alternatives,key=lambda v:(ret(p,v[0]),benefit(v[0],m)))
        return max(alternatives,key=lambda v:(v[1]+self.weight*v[2],
                                              -v[2] if self.mode=='worst_tie' else v[2]))
    def _solve(self,n,p):
        a=self.choice(n,p,-1);b=self.choice(n,p,1)
        return tuple((a[i]+b[i])/2 for i in (1,2,3))

def run():
    results={}
    for mode,w,d in [('optimal',0,1),('worst_tie',0,1),('service_only',0,1),
                     ('myopic',0,1),('no_inquiry',0,1),('optimal',F(1,10),1),
                     ('optimal',0,F(1,2)),('optimal',0,0)]:
        agent=Planner(mode,w,d);out={}
        for n in (1,2,3,4,5,6):
            scores=agent.solve(n,F(1,2))
            out[n]=dict(values=list(map(float,scores)),first=[str(agent.choice(n,F(1,2),m)[0]) for m in (-1,1)])
        results[f'{mode},{w},{d}']=out
    return results
if __name__=='__main__':print(json.dumps(run(),indent=2))
