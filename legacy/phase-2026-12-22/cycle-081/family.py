"""Scope check at more phase counts, requiring one-read certification of all local phases."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json
def audit(d,strong):
    worlds=tuple(product(range(d),range(2),range(2) if strong else (1,)))
    @lru_cache(None)
    def dp(rows,opened):
        types=set(r[:2] for r in rows);k=len({r[0] for r in rows})
        if all(not all((f,g) in types for g in (0,1)) for f in range(d)):
            return F(0),F(k),F(k)
        opts=[]
        for f in range(d+1):
            if not strong and f==d:continue
            if strong:
                ops=[(1,opened,tuple(r for r in rows if r[2]^int(r[1]!=g and r[0]==f))) for g in (0,1)]
            else:
                ops=[(2,opened,tuple(r for r in rows if r[0]==f))]
                ops.extend((1+2*int(not opened),True,tuple(r for r in rows if r[1]!=g and r[0]==f)) for g in (0,1))
            for fee,o,yes in ops:
                if not yes or yes==rows:continue
                no=tuple(r for r in rows if r not in yes)
                a,b=dp(yes,o),dp(no,o);p=F(len(yes),len(rows))
                opts.append((fee+p*a[0]+(1-p)*b[0],p*a[1]+(1-p)*b[1],p*a[2]+(1-p)*b[2]))
        v=min(t[0] for t in opts)
        return v,min(t[1] for t in opts if t[0]==v),max(t[2] for t in opts if t[0]==v)
    return dp(worlds,False)
def run():
    result=[]
    for d in (2,3,4,5):
        weak=audit(d,False);raw=audit(d,True)
        result.append(dict(candidate_phases=d,restricted=weak,retained=raw))
    return result
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
