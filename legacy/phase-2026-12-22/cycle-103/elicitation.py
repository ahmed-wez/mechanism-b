"""Outcome escrow for a privately known loss, and the correlated-demand compatibility test."""
import sys,json
from pathlib import Path
from fractions import Fraction as F
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-100'))
from menu import technology
from commission import values,H,cost
lo,hi=F(1,16),F(1,4)
def mean(xs):return sum(xs,F(0))/len(xs)
@lru_cache(None)
def policy(v,s): return technology(v-s,H,cost)
def W(s):return mean([policy(v,s)[0] for v in values])
def Q(s):return mean([policy(v,s)[1] for v in values])
def prob(h,s,rho):
    group=values[4:] if h==lo else values[:4]
    return (1-rho)*Q(s)+rho*mean([policy(v,s)[1] for v in group])
def interval(rho):
    return ((hi-lo)*prob(lo,hi,rho),(hi-lo)*prob(hi,lo,rho))
def run():
    stakes={h:W(0)-W(h) for h in (lo,hi)}
    margins={}
    for h,s in ((lo,hi),(hi,lo)):
        margins[str(h)]=str(stakes[s]-stakes[h]-(s-h)*Q(s))
        assert F(margins[str(h)])>0
    a,b=interval(0);c,d=interval(1)
    threshold=(b-a)/((b-a)+(c-d))
    assert interval(threshold)[0]==interval(threshold)[1] and 0<threshold<1
    return dict(noncustomer_deposits={str(k):str(v) for k,v in stakes.items()},
                truthful_margin=margins,noncustomer_increment={str(h):str(h*Q(0)-stakes[h]) for h in (lo,hi)},
                separating_threshold=str(threshold),
                intervals={str(r):[str(v) for v in interval(r)] for r in (0,F(1,4),F(1,2),1)})
if __name__=='__main__':print(json.dumps(run(),indent=2))
