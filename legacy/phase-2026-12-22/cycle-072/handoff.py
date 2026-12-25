"""Hand the pool to a matching market, with both customers allowed to use the remote press."""
import json
from fractions import Fraction as F
from functools import lru_cache
from admission import dispatch,evaluate
from matching import assignment
def run(remote,side):
    @lru_cache(None)
    def terminal(a,b):
        W,lo,hi,edges,p,_,_=assignment((a,b),remote)
        tag='E' if (0,1) in edges else 'other'
        return (lo if side=='buyer' else hi),p[0],p[1],tag
    unbound=dispatch(terminal,False);safe=dispatch(terminal,True)
    return dict(remote=remote,market_side=side,protection_cost=str(unbound[0]-safe[0]),
                violating_histories=unbound[1],nonviable=str(unbound[2]),
                all_F=str(unbound[3]),all_E=str(unbound[4]),local_E=str(unbound[5]))
def main():
    return dict(matching=[run(s,side) for s in ((0,0),(1,2),(2,2)) for side in ('buyer','seller')],
                advance_commit=evaluate(F(31,2),mode='early'),
                selective_read=evaluate(F(31,2),F(1,8),selective=True))
if __name__=='__main__':print(json.dumps(main(),indent=2))
