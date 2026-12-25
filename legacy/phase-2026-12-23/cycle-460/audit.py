"""Search the full hardware menu for a cheaper second read on all balanced eight-site requests."""
import numpy as np
from itertools import combinations
from organism import probes,HERE
import json
R=np.eye(8)[::2]-np.eye(8)[1::2]
ys=[]
for plus in combinations(range(8),4):
    y=-np.ones(8);y[list(plus)]=1;ys.append(y)
ys=np.array(ys);k=np.sum(ys[:,::2]==ys[:,1::2],axis=1)
for budget,designs in [(0,[R]),(1,[np.vstack([R,v]) for v in probes(8)])]:
    feasible=np.zeros(len(ys),bool)
    for V in designs:
        residual=ys-ys@np.linalg.pinv(V)@V
        feasible|=np.max(np.abs(residual),axis=1)<1e-9
    assert np.array_equal(feasible,k//2<=budget)
print('70 signed balanced requests; complete single-additional-probe search matches lower bound')
from gate import check
from scipy.special import ndtr
rng=np.random.default_rng(4603);D=(12/24)**2
old=rng.normal(0,np.sqrt(1-D),500000);phys=old+rng.normal(0,np.sqrt(D),len(old));benefit=rng.normal(0,.8/np.sqrt(6),len(old))
ref=check(24,12);read=abs(old)<ref['threshold']
v=np.mean(phys*np.sign(np.where(read,phys+benefit,old)))
assert abs(v-ref['adaptive'])<.004
print('500000 decision replays, private return',v,'vs analytic',ref['adaptive'])
