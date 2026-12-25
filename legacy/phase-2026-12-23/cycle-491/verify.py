"""Use exact edge-polynomial integration and separate controlled-reference weight fitting."""
from fractions import Fraction as F
import json
import numpy as np
import study as s

tri=[(0,0),(1,0),(0,1)]
v=[F(3,5),F(4,5)]
K=[[F(26,100),F(11,100)],[F(11,100),F(21,100)]]
def loop(m):
    total=F(0)
    for a,b in zip(tri,tri[1:]+tri[:1]):
        step=[j-i for i,j in zip(a,b)]
        start=sum(x*y for x,y in zip(v,a))
        slope=sum(x*y for x,y in zip(v,step))
        # Exact integral of (start+slope*t)^3 on the unit interval.
        cub=start**3+F(3,2)*start**2*slope+start*slope**2+slope**3/4
        for j in range(2):
            linear=sum(K[j][k]*(F(a[k])+F(step[k],2)) for k in range(2))
            total+=step[j]*m[j]*(linear+F(1,25)*v[j]*cub)
    return total
d=json.loads((s.HERE/'diagnosis.json').read_text())
for key,mask in [('load_preserving',[1,1]),('new_readout',[F(6,5),F(3,10)])]:
    assert abs(float(loop(mask))-d[key][1])<1e-12
# Select a work coefficient by minimizing error to an independently unloaded reference.
# Every candidate can use this reference during commissioning.
def fit_weight(M,correct):
    x=s.standards
    y,f,_=s.sense(x,np.array([.2,-.1]),s.parent_K,M,0)
    t=s.sense(np.zeros(2),np.array([.2,-.1]),s.parent_K,M,0)[0]
    if correct:y-=f@M.T
    return np.sum(f*(y-t))/np.sum(f*f)
weights=[fit_weight(s.I,cor) for cor in (False,True)]
assert np.allclose(weights,[1,0])
r=json.loads((s.HERE/'results.json').read_text())
assert r['new_sensor']['corrected_private']['reference_loss']>.004
assert r['new_sensor']['recommissioned_private']['reference_loss']<1e-15
assert r['new_sensor']['recommissioned_protective']['protective_loss']<r['new_sensor']['recommissioned_private']['protective_loss']
print('Exact loop integrals',loop([1,1]),loop([F(6,5),F(3,10)]),'reference-selected weights',weights)
