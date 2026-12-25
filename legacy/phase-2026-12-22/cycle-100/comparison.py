"""Direct alternatives and independent checks of whole-record vs selective evidence pricing."""
from fractions import Fraction as F
import json
from menu import technology
from commission import H,cost,posterior,cs,values,solve

def mean(n,h):return sum(a*b for a,b in zip(posterior(n,h),cs))
def run():
    nodes=0
    for n in range(H+1):
        for h in range(n+1):
            truthful=mean(n,h)
            # Authentic successful observations can be shown individually. Every unused
            # or missing record among the known triggered trials is priced as a failure.
            for shown in range(n-h+1):
                assert mean(n,n-shown)>=truthful
                assert mean(H,H-shown)>=truthful
            nodes+=1
    ranked=[]
    for x in values:
        V,Q,R=technology(x,H,cost)
        total=sum(V+(w-x)*Q for w in values if w>=x)/len(values)
        ranked.append((total,x))
    f=F(1,1000)
    fixed=[max(0,w-F(7,16)) for w in values]
    optimal=[technology(w,H,cost)[0] for w in values]
    clients=sum(v-f>b for v,b in zip(optimal,fixed))
    q=sum(solve(w,'complete')[3] for w in values)/8
    err=sum(solve(w,'complete')[4] for w in values)/8
    return dict(checked_posteriors=nodes,best_fixed_with_owner_research=list(map(str,max(ranked))),
                owner_expected_gain=str(f*clients/8),paying_clients=clients,
                recipient_expected_increment=str(sum(max(v-f-b,0) for v,b in zip(optimal,fixed))/8),
                signed_exact_trade_probability=str(q),wrong=str(err))
if __name__=='__main__':print(json.dumps(run(),indent=2))
