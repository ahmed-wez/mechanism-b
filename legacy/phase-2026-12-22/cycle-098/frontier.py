"""Optimal no-meter direct allocation under interim BIC, IR and expected budget balance."""
from fractions import Fraction as F
from noise import V,C,N
import json

def run():
    reserve=welfare=volume=F(0)
    weights={}
    for d in reversed(range(N)):
        w=V[d]-C[0]
        virt=w-F(N-1-d,N)
        mass=F(N-d,N*N)
        x=F(1) if virt>=0 else min(F(1),reserve/(-virt*mass))
        reserve+=mass*virt*x; welfare+=mass*w*x;volume+=mass*x
        weights[d]=str(x)
    assert reserve==0
    efficient=F(51,256)
    return dict(optimum=str(welfare),probability=str(volume),by_index_gap=weights,
                net_welfare_room=str(efficient-welfare),
                max_verification_cost_per_trade=str((efficient-welfare)/F(9,16)))
if __name__=='__main__': print(json.dumps(run(),indent=2))
