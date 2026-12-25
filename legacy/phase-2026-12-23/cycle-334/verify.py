"""Angular-grid dynamic program, plus independent checks of observed line choices."""
import json
from pathlib import Path
import numpy as np
from chain import make,weights
r=json.loads(Path('results.json').read_text())
assay=json.loads(Path('assay.json').read_text())
dirs=np.array(json.loads(Path('protocol.json').read_text())['directions'])
for name,row in r.items():
    R,S,A=[row['geometry'][s] for s in ('R','S','angle')]
    # Discretize rotations independently, retaining the largest feasible radius
    # through every allowed next angle on the minor arc. Zero is also attainable.
    angles=np.linspace(0,A,1025)
    kernel=np.cos(angles[:,None]-angles[None,:]).clip(0,1)
    reachable=np.zeros(len(angles));reachable[0]=R
    previous=None
    for n in range(1,9):
        reachable=(kernel*reachable[None,:]).max(axis=1)
        rad=np.minimum(reachable,np.maximum(0,S*np.cos(A-angles)))
        cost=(S*S+rad**2-2*rad*S*np.cos(A-angles))/2
        if str(n) in row:
            assert abs(cost.min()-row[str(n)]['gap'])<1e-6
        if n==assay[name]['min_generations']:
            assert previous < .4*S <= reachable[-1]+1e-7
        previous=reachable[-1]
    (x,y,g),_,t=make(name)
    for d,s in zip(dirs,assay[name]['responses']):
        end=t+d*s
        assert abs((x@d)@(weights(g)*(x@end-y.mean(1))))<1e-12
    print(name,'independent grid, stopping conditions and minimum generations verified')
