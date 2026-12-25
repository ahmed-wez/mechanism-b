"""A forecasting parent chooses its own assays and transfers the evidence to a release decision."""
from fractions import Fraction as F
from functools import cache
import json
def build(stake,limit):
    @cache
    def plan(a,b):
        s,h=2**a,2**b
        # Weighted negative expected Brier loss at its optimal probabilistic forecast.
        stop=-F(stake*s*h,s+h)
        if a+b==limit:return stop,False
        buy=(plan(a+1,b)[0]+plan(a,b+1)[0])/3-F(s+h,4)
        return (buy,True) if buy>stop else (stop,False)
    return plan
def deploy(packet,penalty):
    a,b=json.loads(packet)
    return penalty is not None and 2**a>penalty*2**b
def run(stake,limit):
    plan=build(stake,limit)
    leaves=[]
    def walk(a,b):
        if plan(a,b)[1]:
            walk(a+1,b);walk(a,b+1)
        else:leaves.append((a,b))
    walk(0,0)
    data={}
    for penalty in (None,2,16,64):
        good=harm=reads=risk=F(0)
        for a,b in leaves:
            d=2*3**(a+b)
            s,h=F(2**a,d),F(2**b,d)
            reads+=(a+b)*(s+h)
            risk+=s*h/(s+h)
            if deploy(json.dumps([a,b]),penalty):good+=s;harm+=h
        assert -stake*risk-reads/4==plan(0,0)[0]/2
        data[str(penalty)]=dict(good=str(good),harm=str(harm),expected_queries=str(reads),brier=str(risk),
            log_max_odds=max(a-b for a,b in leaves))
    return data
print(json.dumps({stake:run(stake,9) for stake in (1,16,64,256)},indent=2))
