"""Screen a seller that captures some of the downstream deployment profit."""
from fractions import Fraction as F
from qualification import returns,states,partition
import json
C=F(3,5)
def rent(f):return returns(15,f)['rent']
def bound(T):
    p=returns(15,F(0))['high']
    n=int(T*p)+1 # strict separation below the boundary
    payment=n*(C+F(15,2))+T*rent(C)
    return dict(T=T,exposure_count=n,bonus=str(payment),pilot_cash_reserve=str(payment+15*n),
                per_market_unsafe_increment=str(p),reversal_single=bool(T*p>=1))
def inspect(T,n):
    # Total transfer advantage of selecting the high-price (no-deployment) bundle.
    bonus=n*(C+F(15,2))+T*rent(C)
    cuts=sorted(set(partition(15)+[F(59,100),F(61,100),F(16)]))
    fees=cuts+[(a+b)/2 for a,b in zip(cuts,cuts[1:])]
    failed=[]
    for f in fees:
        advantage=bonus-n*F(15,2)-n*f-T*rent(f)
        if (advantage>0)!=(f<C):failed.append(str(f))
    return failed
def run():
    out=[bound(t) for t in [1,12,16,32,100]]
    for row in out:
        assert not inspect(row['T'],row['exposure_count'])
    assert inspect(16,1)
    damage=returns(15,F(59,100))['welfare']
    # Fixed F interval and entirely unknown captured share. Choose robust test only outside a gray zone.
    T=16;low=F(1,2);high=F(7,10)
    # Largest threshold on unsafe side (test all piecewise-linear vertices);
    # smallest on safe side occurs with zero continuation.
    def band(n):
        points=[F(0),low]+[p for p in partition(15) if 0<p<low]
        lo=max(n*f+T*rent(f) for f in points);hi=n*high
        return lo,hi
    n=next(n for n in range(1,100) if band(n)[0]<band(n)[1])
    lo,hi=band(n)
    return dict(bounds=out,pivotal_rent=str(rent(C)),one_window_fail_examples=inspect(16,1),
                hidden_share_band=dict(T=T,lower=str(low),upper=str(high),n=n,
                net_bonus=str((lo+hi)/2),gross_bonus=str(n*F(15,2)+(lo+hi)/2)))
if __name__=='__main__':print(json.dumps(run(),indent=2))
