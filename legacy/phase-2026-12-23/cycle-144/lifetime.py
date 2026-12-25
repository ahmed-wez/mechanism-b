"""Conditional sensitivity to rare restoration, including harm after discovery."""
from pathlib import Path
import math,json
def sensitivity(p,horizon):
    unresolved=1.;known=0.;cumulative=0.
    for _ in range(horizon):
        known+=p*unresolved;unresolved*=1-p;cumulative+=known
    assert abs(known-(1-(1-p)**horizon))<1e-12
    # Perishable versus persistent fault; one diagnostic attempt per fresh fixture has the same law.
    return dict(attempts=horizon,independent_end=known,persistent_end=p,independent_harm=cumulative,
                persistent_harm=p*horizon)
if __name__=='__main__':
    n=math.ceil(math.log(.05)*100/math.log(.95))
    out=dict(runs=[sensitivity(.01,t) for t in (1,10,100)],zero_failure_trials=n)
    assert 1-.05**(100/n)<=.05 and 1-.05**(100/(n-1))>.05
    Path(__file__).with_name('lifetime.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
