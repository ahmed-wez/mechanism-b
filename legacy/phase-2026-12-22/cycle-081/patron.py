"""Endogenous commissioning with a competitive outside buyer of any remaining tests."""
from functools import lru_cache
from fractions import Fraction as F
from specimen import H,READS,bit,costs,tree
import json
def run():
    def result(patrons,conditional):
        # Cash founder can earn no mark-up against an equally equipped competing
        # lab. At an effective local certificate the buyer may run its own study.
        outsiders=tree(0,patrons)
        @lru_cache(None)
        def best(rows):
            loc,rem=costs(tuple({r[:2] for r in rows}))
            base=(12*loc,12*rem,F(0),F(0))
            if conditional and loc==1:
                score,b,work,*_=outsiders(rows)
                if score<patrons*rem:
                    base=(12*loc,12*b,0,work)
            for op in READS:
                one=tuple(r for r in rows if bit(r,op))
                if not one or one==rows:continue
                zero=tuple(r for r in rows if r not in one)
                a,b=best(one),best(zero)
                avg=lambda i:F(len(one)*a[i]+len(zero)*b[i],len(rows))
                option=(1+avg(0),avg(1),1+avg(2),avg(3))
                if (option[0],option[1]+option[3])<(base[0],base[1]+base[3]):base=option
            return base
        return best(H)
    return {str(m):result(m,True) for m in (0,2,4,5,12)}
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
