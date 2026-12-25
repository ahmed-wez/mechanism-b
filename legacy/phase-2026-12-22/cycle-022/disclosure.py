"""Symmetric equilibrium with private retention and endogenous scientific testimony."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
def evaluate(m,loss=F(1),g=F(2),bad=F(4),setup=F(1),closed=False):
    assert 0<m<=2 and 0<setup<g<=bad
    if closed:
        p,r=F(0),F(1)
    elif m>loss:
        p,r=F(1),F(1)
    elif m==loss:
        # Select the fully revealing equilibrium at the indifference boundary.
        p,r=F(1),F(1)
    else:
        p,r=m/loss,(bad+setup)/(g+bad)
    target_returns=[r*g-(1-r)*bad,(1-r)*g-r*bad,F(0)]
    net=max(target_returns)-setup
    if not closed:
        assert (p==0 or net>=0) and (p==1 or net<=0)
        assert (r==0 or m-p*loss>=0) and (r==1 or m-p*loss<=0)
        assert target_returns[0]==max(target_returns)
    # Exact expectation over world, worker's choice, copy retention and
    # the physical experiment. No posterior or type supplied to copy.
    totals=dict(truth=F(0),source=F(0),reserve=F(0),hits=F(0),private_side=F(0))
    for s,truth,copy,route in product((0,1),(False,True),(False,True),(None,0,1)):
        q=m/2
        weight=F(1,2)*(r if truth else 1-r)*(p if copy else 1-p)*(1-q if route is None else q/2)
        report=s if truth else 1-s
        if route is not None:
            who='source' if route==report else 'reserve'
            totals[who]+=weight*(1+4*(route!=s))
        totals['truth']+=weight*truth
        if copy:
            totals['hits']+=weight*truth
            totals['private_side']+=weight*((g if truth else -bad)-setup)
    assert totals['source']+totals['reserve']==3*m/2 and totals['truth']==r
    # Illustrative 8-job bundle. Prior blind mistakes cause 16 excess hours.
    # No immediate field feedback, same orientation, four hours per mistake.
    exposure=32*(1-r)
    return {**totals,'retention':p,'routing_excess':exposure,
            'all_extra_work':exposure+3*m/2+loss*totals['hits']}
if __name__=='__main__':
    out={}
    for m in map(F,('1/4','3/4','1','5/4','2')):
        for closed in (True,False):
            v=evaluate(m,closed=closed)
            out[str((str(m),closed))]={k:str(n) for k,n in v.items()}
    (ROOT/'disclosure.json').write_text(json.dumps(out,indent=2))
    for key,v in out.items():print(key,v['retention'],v['truth'],v['all_extra_work'])
