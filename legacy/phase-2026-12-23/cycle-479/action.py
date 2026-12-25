"""Compile only the mandate decision; certify its minimum shallow ReLU width."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
import json
from merge import HERE,CAP,max_curve,line
def run():
    models=json.loads((HERE/'specialists.json').read_text())['models']
    widths=Counter();at_vertex=0
    for a,b in combinations(models,2):
        env=max_curve([tuple(p) for p in a['points']],[tuple(p) for p in b['points']])
        if any(y==CAP for _,y in env):
            at_vertex+=1;continue
        roots=[]
        for (l,y),(r,z) in zip(env,env[1:]):
            if (y-CAP)*(z-CAP)<0:roots.append(l+F((r-l)*(CAP-y),z-y))
        knots=[(l+r)/2 for l,r in zip(roots,roots[1:])]
        right_sign=1 if env[-1][1]>CAP else -1
        def score(t):
            if not roots:return right_sign
            changes=sum(r>t for r in roots)
            return right_sign*((-1)**changes)*min(abs(t-r) for r in roots)
        grid=sorted({p[0] for p in env}|set(roots)|set(knots))
        probes=grid+[F(a+b,2) for a,b in zip(grid,grid[1:])]
        # Reconstruct a linear-skip spline with ONLY the claimed number of knots.
        points=[(x,score(x)) for x in [env[0][0],*knots,env[-1][0]]]
        assert all((line(points,x)<=0)==(line(env,x)<=CAP) for x in probes)
        widths[len(knots)]+=1
    return dict(minimum_widths=widths,threshold_at_vertex=at_vertex)
if __name__=='__main__':print(json.dumps(run(),indent=2))
