"""Independent arithmetic checks using archived data and serialized children."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
import numpy as np

here=Path(__file__).resolve().parent
r=json.loads((here/'results.json').read_text())
# Enumerate variable-length local investigations on a signed input with cancellation.
initial=tuple(map(F,[1,-4,4,0,-3,2]))
means=[sum(initial[:k])/k for k in range(1,7)]
states={initial}
for t in range(8):
    following=set()
    for state in states:
        assert min(means)<=state[0]<=max(means)
        for i in range(5):
            v=list(state)
            v[i]=v[i+1]=(state[i]+state[i+1])/2
            following.add(tuple(v))
    states=following
sw=json.loads((here/'switching.json').read_text())
from sys import path
path.insert(0,str(here.parent/'cycle-479'))
from merge import load
_,Y=load()
Y=Y/1000
z=np.eye(10)
g=[]
for group,(a,b) in zip(sw['calibration_groups'],sw['pairs']):
    X=Y[group]-Y[group].mean(axis=0)
    u=X[:,b]-X[:,a]
    fit=np.linalg.lstsq(u[:,None],X,rcond=None)[0][0]
    g.append(np.eye(10)-np.outer(fit,z[b]-z[a]))
vals=np.linalg.eigvals(g[1]@g[0])
assert abs(max(abs(vals))-sw['multiplier'])<1e-10
for key in ['parent','long_pair','learned_update','redesigned']:
    row=r[key]
    assert abs(row['error_after']+row['old_bound'])<1e-8 if key=='parent' else abs(row['error_after'])>row['old_bound']
print('Verified bounded prefix range on all five-edge schedules through depth seven; independently fitted switching spectrum.')
