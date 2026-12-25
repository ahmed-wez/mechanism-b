"""Independent enumeration of every two-period deterministic contingent strategy."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json

def payoff(strategy,hold,flip):
    initial,*children=strategy
    total=[F(0),F(0)]
    for world,rev,stable,noise in product(range(2),repeat=4):
        mass=F(1,2)*(flip if rev else 1-flip)*(hold if stable else 1-hold)*(F(1,4) if noise else F(3,4))
        future=world if stable else 1-world
        signal={'assay':world^rev^noise,'reference':rev^noise,'override':world,'safe':0}[initial]
        for a,w in ((initial,world),(children[signal],future)):
            total[0]+=mass*(10*w if a=='override' else 0 if a=='reference' else 7)
            total[1]+=mass*(0 if a in ('reference','override') else 7)
    return tuple(total)

def optimize(hold,flip):
    actions=('safe','assay','reference','override')
    policies=list(product(actions,repeat=3))
    return max((payoff(pi,hold,flip),pi) for pi in policies)

if __name__=='__main__':
    results={}
    for hold,flip in product([F(0),F(1,2),F(3,4),F(9,10),F(1)],[F(0),F(1,4),F(1,2)]):
        effective=F(1,2)+abs((2*hold-1)*(1-2*flip))/4
        value,policy=optimize(hold,flip)
        assert value[0]==14+max(F(0),(10*effective-7)/2)
        results[f'{hold},{flip}']={'private':str(value[0]),'human':str(value[1]),'policy':policy}
    Path(__file__).with_name('boundary.json').write_text(json.dumps(results,indent=2)+'\n')
