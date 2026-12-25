"""Independent terminal-outcome integration and hidden-discovery equilibrium checks."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
from timing import GRID,TREAT
def calc(b,c,first,owner,x,u,v):
    pay=[F(0),F(0)]
    for hit,second in product((0,1),repeat=2):
        y=v if hit else u
        p=(x if hit else 1-x)*(y if second else 1-y)
        who=owner if hit and second else first if hit else 1-first if second else None
        gross=((40,c),(b,40),(10,10))[2 if who is None else who]
        for i in (0,1):
            cost=25*(x if i==first else y)**2
            pay[i]+=p*(gross[i]-cost)
    return pay
root=Path(__file__).resolve().parent
original=json.loads((root/'results.json').read_text())
pool={}
for name,(b,c) in TREAT.items():
    for (first,owner) in product((0,1),repeat=2):
        for row in original[name][f'{first}/{owner}']:
            x,u,v=(F(row[k]) for k in ('effort','after_failure','after_tip'))
            current=calc(b,c,first,owner,x,u,v)
            assert list(map(str,current))==[row['principal'],row['agent']]
            for alternative in GRID:
                assert calc(b,c,first,owner,alternative,u,v)[first]<=current[first]
                for a,d in ((alternative,v),(u,alternative)):
                    assert calc(b,c,first,owner,x,a,d)[1-first]<=current[1-first]
    # No first discovery disclosed; on the ensuing search neither player's
    # effort depends on the other's actual success.
    pool[name]=[]
    for x,y in product(GRID,repeat=2):
        pay=calc(b,c,0,0,x,y,y)
        if all(calc(b,c,0,0,t,y,y)[0]<=pay[0] for t in GRID) and all(
            calc(b,c,0,0,x,t,t)[1]<=pay[1] for t in GRID):
            pool[name].append([str(z) for z in (x,y,*pay)])
(root/'pooling.json').write_text(json.dumps(pool,indent=2)+'\n')
print(pool)
