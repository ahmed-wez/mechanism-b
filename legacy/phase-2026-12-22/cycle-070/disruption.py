"""Clear the auction before a shared shutdown of the outside delivery route is revealed."""
from fractions import Fraction as F
from itertools import product
from auction import value
import json
def run(h,t=4):
    def v(s):
        return (1-h)*value(t,*s,F(0))+h*value(t,*s,F(0),False)
    base=v((0,0))+v((2,2))
    rows=[(v((a,b))+v((2-a,2-b))-base,(a,b)) for a,b in product(range(3),repeat=2)]
    top=max(x for x,s in rows)
    return dict(closure=str(h),gain=str(top),choices=[s for x,s in rows if x==top])
if __name__=='__main__':print(json.dumps([run(p) for p in (F(0),F(1,8),F(1,2),F(1))],indent=2))
