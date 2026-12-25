"""Account for funds and compare a common implemented continuation against coalition deviations."""
from fractions import Fraction as F
from audit import replay
import json

def main():
    R=F(3,8)
    protected=replay(3,16,1,F(1,4),True)
    target=list(map(F,protected['components']))
    default=list(map(F,replay(3,16,0,0)['components']))
    checks=[]
    # Owner may act alone, accept a newcomer side payment, renegotiate with incumbent,
    # or renegotiate with both. An incumbent that participates cancels its own royalty in the sum.
    for h,n in ((R,0),(R,F(1,4)),(1,0),(1,F(1,4))):
        alt=replay(3,16,h,n)
        assert F(alt['total'])==target[0]+h*target[1]+n*target[2]
        checks.append(dict(incumbent_weight=str(h),newcomer_weight=str(n),
                           violating_histories=alt['unsupported_histories']))
    owner=target[0]-default[0]+R*target[1]-F(5,8)-F(1,10)
    incumbent=target[1]-default[1]-R*target[1]+F(5,8)
    newcomer=(target[2]-default[1])/4+F(1,10)
    assert min(owner,incumbent,newcomer)>0
    return dict(roi=dict(owner=str(owner),incumbent=str(incumbent),newcomer=str(newcomer)),checks=checks,
                opening_funds='29/40',royalty=str(R),incumbent_rebate='5/8',newcomer_rebate='1/10')
if __name__=='__main__':print(json.dumps(main(),indent=2))
