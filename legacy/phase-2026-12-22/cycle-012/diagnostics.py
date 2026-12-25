"""Exact Bayes risk with stopping, and a matched-reference redesign."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from pathlib import Path
import json
import math

@lru_cache(None)
def decide(odds,credits):
    p=odds/(1+odds)
    # A wrong decision costs one. Abstention costs one third in forgone service.
    actions=[(min(p,1-p), 'serve'),(F(1,3),'abstain')]
    if credits:
        up=(1+p)/3
        risk=up*decide(2*odds,credits-1)[0]+(1-up)*decide(odds/2,credits-1)[0]
        actions.append((risk,'probe'))
    return min(actions)

def redesign():
    # Fresh work order handed to either tray. The same background crew pulse
    # can affect both workload readers. Learn the diagnostic from commissioning.
    calibrations=[((side^pulse,pulse),side) for side,pulse in product(range(2),repeat=2)]
    subsets=[(),(0,),(1,),(0,1)]
    surviving=[]
    for ports in subsets:
        for orientation in range(2):
            if all((sum(read[i] for i in ports)+orientation)%2==y for read,y in calibrations):
                surviving.append((ports,orientation))
    assert surviving==[((0,1),0)]
    ports,orientation=surviving[0]
    return {name:sum((sum(read[i] for i in ports)+orientation)%2!=side
                      for side,pulse in product(range(2),repeat=2)
                      for read in [(side^pulse,pulse^flip)])
            for name,flip in [('common_pulse',0),('reference_orientation_reversed',1)]}

if __name__=='__main__':
    table={}
    for budget in range(9):
        risk,action=decide(F(1),budget)
        # Using half a unit for abstention dominates the optimum risk above;
        # check the lower bound directly with the weaker 1/3 abstention cost.
        lower=(1/6)*math.exp(-budget*math.log(2)/3)
        assert risk>=lower
        table[budget]=dict(risk=str(risk),first_action=action,lower=lower)
    out=dict(finite_information=table,paired=redesign())
    print(json.dumps(out,indent=2))
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2))
