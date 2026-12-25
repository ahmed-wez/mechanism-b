"""Synthesize a buyback menu on a credit grid, including value of inherited classification."""
from pathlib import Path
import sys,json
from fractions import Fraction as F
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-103'))
from elicitation import interval,lo,hi
from option import deposit
types={'L':(lo,lo),'F':(hi,hi),'I':(hi,lo)}
truth={'L':'release','F':'repair','I':'keep'}
gap=lambda: interval(1)[0]-interval(1)[1]

def score(t,x,y,n,z,spot=None):
    h,g=types[t]
    continuation=n*(interval(1)[int(h==hi)]-z)
    uncovered=h if spot is None else h-max(F(0),g-spot)
    return dict(release=x-uncovered,repair=y-(h-g)+continuation,keep=continuation)

def synth(n,cap,spot=None):
    z=deposit[hi]-deposit[lo]
    best=None
    for b in range(1,13):
        y=F(b,64)
        for a in range(1,1+int(cap*64)):
            x=F(a,64)
            margin=min(sc[truth[t]]-max(v for k,v in sc.items() if k!=truth[t])
                       for t in types for sc in [score(t,x,y,n,z,spot)])
            if margin<=0:continue
            key=(x,y,-margin)
            if best is None or key<best:best=key
    if best is None:return None
    x,y,neg=best
    return dict(release_credit=str(x),repair_credit=str(y),minimum_margin=str(-neg))
def run():
    return dict(gap=str(gap()),residual_range=str(hi-lo),minimum_tests_per_followup=str(gap()/(hi-lo)),
                menus={str(p):{str(n):synth(n,F(5,16),p) for n in range(1,4)} for p in (None,F(3,16),F(1,16))})
if __name__=='__main__':print(json.dumps(run(),indent=2))
