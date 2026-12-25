"""Equilibrium checks with an optional, outcome-producing receipt audit and competitive opt-out."""
from elicitation import F,lo,hi,mean,policy,prob,values,interval
import json
A=F(7,8);bond=F(1,32);price=F(3,16)
deposit={lo:F(13,250),hi:F(3,50)}

def evaluate(h,subsidy=F(0),benefit=None,old=False):
    g=h if benefit is None else benefit
    hurdle=max(F(0),price-subsidy-g) if not old else F(0)
    b=interval(1)[int(h==hi)]
    advantage=b-(deposit[hi]-deposit[lo])
    checked=max(advantage-hurdle,-bond)
    return (1-A)*advantage+A*checked
def run():
    rows={}
    for h,group in ((lo,values[4:]),(hi,values[:4])):
        subscriber=deposit[h]-mean([policy(v,0)[0]-policy(v,h)[0] for v in group])
        person=h*prob(h,0,1)-deposit[h]
        gain=evaluate(h)
        assert min(subscriber,person)>0 and ((gain>0)==(h==hi))
        rows[str(h)]=dict(subscriber_gain=str(subscriber),person_gain=str(person),high_vs_low=str(gain))
    low,high=interval(1);delta=deposit[hi]-deposit[lo]
    max_rebate=price-lo-(low-delta)/A
    assert max_rebate>0 and evaluate(lo,F(1,50))>0 and evaluate(lo,old=True)>0
    assert evaluate(hi,benefit=lo)<0
    low_group=values[4:]
    DLmin=mean([policy(v,0)[0]-policy(v,lo)[0] for v in low_group])
    DHmax=hi*prob(hi,0,1)
    return dict(rows=rows,maximum_receipt_discount=str(max_rebate),
        lower_bound_audit_rate_with_participation=str((low-(DHmax-DLmin))/(price-lo)),
        stale_receipt_low_gain=str(evaluate(lo,old=True)),discounted_receipt_low_gain=str(evaluate(lo,F(1,50))),
        irreversible_high_gain=str(evaluate(hi,benefit=lo)),bare_gap=str(low-high))
if __name__=='__main__':print(json.dumps(run(),indent=2))
