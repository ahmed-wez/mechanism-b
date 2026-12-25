"""Check the funded rectangle for two suppliers against every monotone grid rule."""
from itertools import product
from fractions import Fraction as F
from pathlib import Path
import json

root=Path(__file__).resolve().parent
grid=[F(i,4) for i in range(5)]
need=F(5,4)
def enumerate_rules(extra):
    # A monotone set in two dimensions has a nonincreasing column cutoff.
    checked=0;best=0
    for cuts in product(range(6),repeat=5):
        if any(a<b for a,b in zip(cuts,cuts[1:])) or cuts[-1]==5:continue
        covered=[(i,j) for i,j in product(range(5),repeat=2) if j>=cuts[i]]
        checked+=1
        for i,j in covered:
            t1=next(grid[k] for k in range(5) if cuts[k]<=j)
            t2=grid[cuts[i]]
            if t1+t2+extra<need:break
        else:best=max(best,len(covered))
    rect=max((sum(v>=a for v in grid)*sum(v>=b for v in grid)
              for a,b in product(grid,repeat=2) if a+b+extra>=need),default=0)
    assert best==rect
    return dict(monotone_nonempty_rules=checked,max_profiles=best,total=25)
if __name__=='__main__':
    data={str(w):enumerate_rules(w) for w in (F(0),F(1,2),F(1),F(5,4))}
    (root/'pooled.json').write_text(json.dumps(data,indent=2)+'\n')
    print(data)
