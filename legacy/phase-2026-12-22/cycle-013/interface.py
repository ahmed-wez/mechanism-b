"""Minimize attainable private side-job profit while preserving routing accuracy."""
from pathlib import Path
from itertools import product
import json
import numpy as np
from scipy.optimize import linprog

root=Path(__file__).resolve().parent
stages=json.loads((root.parent/'cycle-011/science.json').read_text())['H']['stages']
results=[]
for stage in stages:
    rule=stage['model']
    p=sum(rule['cells'][''.join(str(x[i]) for i in rule['ports'])] for x in product(range(2),repeat=3))/8
    for epsilon in [0,p/6,p/3]:
        # x,y = joint false negative/positive masses. v0,v1 bound the
        # optimal private return conditioned on each recommendation times its mass.
        res=linprog([0,0,1,1],A_ub=[[1,1,0,0],[1,3,-1,0],[-1,-3,0,-1]],
                    b_ub=[epsilon,3*(1-p),-p],bounds=[(0,p),(0,1-p),(0,None),(0,None)])
        assert res.success and abs(res.fun-max(0,p-3*epsilon))<1e-9
        results.append(dict(outsider_probability=p,error_budget=epsilon,private_premium=res.fun,
                            false_negative=res.x[0],false_positive=res.x[1]))
(root/'interface.json').write_text(json.dumps(results,indent=2))
print('over 128 jobs: truthful private premium',32*sum(r['private_premium'] for r in results if not r['error_budget']))
print('minimum expected wrong routes for zero premium',32*sum(r['false_positive'] for r in results if r['private_premium']==0))
