"""Late contextual evidence can support a contingent deposit even with identical substitute values."""
import json
from option import F,lo,hi,interval,policy,prob,values,mean

def run():
    eta=F(9,10)
    deposits={lo:(F(13,250),F(13,250)),hi:(F(1,5),F(1,25))}
    rows={}
    for i,(h,group) in enumerate(((lo,values[4:]),(hi,values[:4]))):
        def expected(s):
            ds=deposits[s]
            return eta*ds[i]+(1-eta)*ds[1-i]
        diff=expected(hi)-expected(lo)
        advantage=interval(1)[i]-diff
        sub=expected(h)-mean([policy(v,0)[0]-policy(v,h)[0] for v in group])
        outsider=h*prob(h,0,1)-expected(h)
        assert (advantage>0)==(h==hi) and min(sub,outsider)>0
        rows[str(h)]=dict(high_over_low=str(advantage),subscriber_gain=str(sub),person_gain=str(outsider))
    # Both account holders must be able to fund the worst pre-tag contribution.
    return dict(accuracy=str(eta),types=rows,high_report_reserves=[str(max(deposits[hi])),str(hi-min(deposits[hi]))])
if __name__=='__main__':print(json.dumps(run(),indent=2))
