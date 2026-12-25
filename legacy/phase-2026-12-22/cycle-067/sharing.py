"""Compare simultaneous voluntary claims with a public second opportunity."""
from fractions import Fraction as F
import json
def run():
    p=F(1,2);v=2;r=1;m=1;s=F(3,4);setup=F(1,16)
    # In a two-user symmetric mixed equilibrium, each acts when the other skips
    # with probability r/v. Each incurs the claim cost even on duplicate claims.
    q=1-F(r,v)
    result=[]
    for label,miss,claims in [('simultaneous',(1-q)**2,2*q),('serial',F(0),F(1))]:
        cash=(1-p)*s+p*((1-miss)*m+miss*s)-setup
        result.append(dict(policy=label,cash_before_delay=str(cash),missed_jobs=str(p*miss),
                           people_missing_service=str(2*p*miss),real_claim_cost=str(p*claims*r)))
    gain=F(result[1]['cash_before_delay'])-F(result[0]['cash_before_delay'])
    assert gain==F(1,32)
    return dict(policies=result,serial_delay_threshold=str(gain))
if __name__=='__main__':print(json.dumps(run(),indent=2))
