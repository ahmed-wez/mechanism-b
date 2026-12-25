"""Independent normalized LP with a latent instruction correction and physical range."""
import numpy as np
from scipy.optimize import linprog
from audit import differences,root
from fractions import Fraction as F
import json
data=json.loads((root/'uncertainty.json').read_text())
def solve(pair,linked):
    odds=[]
    for intercept,slope,half in [(50,-50,-1),(25,0,1)]:
        # Variables y=1/range, x=weight/range, odds and relative instruction correction.
        rows=[[0,-1,0,0],[-1,1,0,0],[half*.5,-half,0,0]]
        for j,(a,b) in enumerate(pair):
            rows.append([-float(a),float(a-b),0 if linked else -1,
                         (2*j-1) if linked else 0])
        rows.extend([[0,0,-1,1],[0,0,-1,-1]])
        r=linprog([0,0,1,0],A_ub=rows,b_ub=[0]*len(rows),
                  A_eq=[[intercept,slope,0,0]],b_eq=[1],
                  bounds=[(0,None),(0,None),(0,None),(None,None)])
        if r.success:odds.append(r.fun)
    t=min(odds,default=None)
    return 1 if t is None else t/(1+t)
for item in data['rows']:
    i=item['id']
    if i==1:pairs=differences()
    for k,linked in [('shared',True),('independent',False)]:
        assert abs(float(F(item[k]))-solve(pairs[i],linked))<1e-8
print('Verified all 780 sharp contamination bounds.')
