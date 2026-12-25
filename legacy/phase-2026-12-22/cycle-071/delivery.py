"""Verify actual future-batch delivery, including profit ties and the option to abandon."""
from fractions import Fraction as F
from functools import lru_cache
import json
from continuation import contract
from dispatch import bid,beta,viable
@lru_cache(None)
def failure(t,a,b):
    if not t:return F(0)
    error=F(0)
    for demand in (0,1):
        best=bid*(a+b);bad=F(1)
        for x in range(a+1):
            for y in range(b+1):
                sold=bid*(a+b-x-y)
                for fulfilled in (0,1):
                    st=[x,y];st[demand]-=fulfilled
                    if min(st)<0:continue
                    states=[st]
                    for act in (0,1):
                        if st[1-act]:
                            z=st.copy();z[1-act]-=1;z[act]+=2;states.append(z)
                    for nx,ny in states:
                        score=sold+beta*contract(t-1,nx,ny,16 if fulfilled else 0)
                        if score<best:continue
                        risk=failure(t-1,nx,ny) if fulfilled else F(1)
                        if score==best:bad=max(bad,risk)
                        else:best=score;bad=risk
        error+=bad/2
    return error
def main():
    # No current path can grow stock by more than two per shift.
    valid=[(a,b) for a in range(13) for b in range(13-a) if viable(a,b)]
    worst=max(failure(3,a,b) for a,b in valid)
    assert worst==0 and all(contract(3,a,b,16)>bid*(a+b) for a,b in valid)
    return dict(viable_states=len(valid),max_optimal_batch_failure=str(worst))
if __name__=='__main__':print(json.dumps(main(),indent=2))
