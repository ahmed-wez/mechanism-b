"""Fund consequential protection before demand is known, retaining the freedom to change routes."""
from representation import technology,H,cost,values,F,mean
import json
def run():
    m=F(1,4);premium=F(1,8)
    base=[technology(v,H,cost) for v in values]
    safe=[technology(v-m,H,cost) for v in values]
    ceilings=[m+y[0]-x[0] for x,y in zip(base,safe)]
    floors=[m*(1-x[1]) for x in base]
    lo,hi=mean(floors),mean(ceilings)
    assert lo<premium<hi
    critical=(hi-lo)/(hi-min(ceilings))
    tests={}
    for rho in (F(0),F(1,4),F(1,2),F(1)):
        cap=[rho*z+(1-rho)*hi for z in ceilings]
        floor=[rho*z+(1-rho)*lo for z in floors]
        tests[str(rho)]=dict(private_uniform_ceiling=str(min(cap)),common_floor=str(lo),
                             total_strict=min(cap)>lo,public_band_min_room=str(min(b-a for a,b in zip(floor,cap))))
    return dict(premium=str(premium),outsider_reserve=str(m-premium),premium_low=str(lo),premium_high=str(hi),
                subscriber_gain=str(hi-premium),noncustomer_gain=str(premium-lo),
                private_persistence_threshold=str(critical),renewals=tests)
if __name__=='__main__':print(json.dumps(run(),indent=2))
