"""Compare the best attainable screening return with any efficient-research implementation."""
from fractions import Fraction as F
import json
from menu import technology
from commission import cost,H,values

def study(scores):
    n=len(values)
    plans=[technology(x,H,cost) for x in scores]
    rents=[F(0)]
    for i in range(1,n):rents.append(rents[-1]+(values[i]-values[i-1])*plans[i-1][1])
    rows=[]
    for i,(v,x,(option,q,reads),u) in enumerate(zip(values,scores,plans,rents)):
        p0=(v-x)*q-u;p1=p0+x if q else p0
        assert max(p0,p1)<=v
        if q: assert technology(p1-p0,H,cost)==plans[i]
        else: assert technology(p1-p0,H,cost)[1]==0
        rows.append((q,p0,p1,option+p0,option+(v-x)*q,reads))
    assert all(u>=w*q-p0*(1-q)-p1*q for w,u in zip(values,rents) for q,p0,p1,_,_,_ in rows)
    return dict(owner=str(sum(r[3] for r in rows)/n),buyer=str(sum(rents)/n),
                total=str(sum(r[4] for r in rows)/n),reads=str(sum(r[5] for r in rows)/n),
                plans=[[str(x) for x in r[:3]] for r in rows],
                reserve_price_only=str(max(max(-r[1],-r[2],0) for r in rows)))
if __name__=='__main__':
    virtual=[x-F(7-i,8) for i,x in enumerate(values)]
    result=dict(efficient=study(values),monopoly=study(virtual))
    assert F(result['monopoly']['owner'])==sum(technology(x,H,cost)[0] for x in virtual)/8
    print(json.dumps(result,indent=2))
