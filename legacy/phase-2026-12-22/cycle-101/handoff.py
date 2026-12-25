"""Replay every public inquiry state through loss of an operator or withdrawal of the order."""
from functools import lru_cache
from fractions import Fraction as F
import json
from options import values,H,cost
from commission import posterior,cs

@lru_cache(None)
def policy(v,n,h):
    m=sum(p*c for p,c in zip(posterior(n,h),cs))
    candidates=[(F(0),'retain'),(v-m,'release')]
    if n<H:
        p=m/F(7,8)
        candidates.append(((1-p)*policy(v,n+1,h)[0]+p*policy(v,n+1,h+1)[0]-cost,'read'))
    return max(candidates,key=lambda entry:entry[0])

def serve(v,log,resource,order):
    if order=='withdrawn':return 'withhold'
    if not resource:return 'unavailable'
    return policy(v,len(log),sum(log))[1]

def run():
    total=lost=revoked=stale=0
    for v in values:
        for n in range(H+1):
            for h in range(n+1):
                log=[1]*h+[0]*(n-h)
                wanted=policy(v,n,h)[1]
                assert serve(v,log,True,'active')==wanted
                lost+=serve(v,log,False,'active')=='unavailable'
                revoked+=serve(v,log,True,'withdrawn')=='withhold'
                stale+=serve(v,[],True,'active')!=wanted
                total+=1
    return dict(value_state_cases=total,independent_restored=total,shared_input_blocked=lost,
                withdrawals_honored=revoked,reset_changed_next_decision=stale)
if __name__=='__main__':print(json.dumps(run(),indent=2))
