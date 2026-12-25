"""Holder sees behavior and reports, never the investigator's private objective."""
from functools import lru_cache
from fractions import Fraction as F
from options import E,K,SLOTS
from exchange import tests,utility,H,late
from motive import policy
import json
def run():
    public=policy(SLOTS,1,K,1,False,E)
    @lru_cache(None)
    def imitate(rows):
        _,s=utility(rows);stop=(late(rows,SLOTS),s,s,0)
        v,op=public(rows)
        if op is None:return stop,False
        _,x,y,p=next(t for t in tests(rows) if t[0]==op)
        left=imitate(x)[0];right=imitate(y)[0]
        c,h,s,n=[p*a+(1-p)*b for a,b in zip(left,right)]
        cont=(E+c,h-K,s,1+n)
        return (cont,True) if cont[0]<stop[0] else (stop,False)
    thresholds=[]
    def walk(rows,path):
        h,a=public(rows);c,accept=imitate(rows)
        if a is None:return
        _,outside=utility(rows)
        # Proposing the specified query has no cost if the cash investigator
        # refuses. Only an accepted query incurs the holder's handling charge.
        threshold=max(F(0),F(outside-c[1],h[1]-c[1])) if h[1]>c[1] else F(0)
        thresholds.append(dict(path=path,threshold=threshold,cash_accept=accept))
        if accept:
            _,x,y,p=next(t for t in tests(rows) if t[0]==a)
            walk(x,path+'1');walk(y,path+'0')
    walk(H,'')
    return dict(cash_imitation=imitate(H)[0],aligned=public(H)[0],
                max_threshold=max(r['threshold'] for r in thresholds),pooling=thresholds)
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
