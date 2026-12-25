"""Test common-metric stability and refitted-metric switching using commissioning data only."""
import json
import numpy as np
import study as s

keys,_=s.load()
# Split on angle of attack, a commissioning covariate; assign ties by stable row ID.
ix=sorted(s.ids[:37],key=lambda i:(keys[i][1],int(i)))
def covariance(ids):
    return np.cov(s.y[ids].T)
C,D=covariance(ix[:18]),covariance(ix[18:])
def gain(metric,d):
    return metric@d/(d@metric@d)
def projection(metric,d):
    return s.eye-np.outer(gain(metric,d),d)
best=None
for a in s.pairs:
    d=s.eye[a[1]]-s.eye[a[0]]
    for b in s.pairs:
        e=s.eye[b[1]]-s.eye[b[0]]
        value=float((e@gain(C,d))*(d@gain(D,e)))
        if best is None or abs(value)>abs(best[0]):best=value,a,b
lam,a,b=best
d=s.eye[a[1]]-s.eye[a[0]]
e=s.eye[b[1]]-s.eye[b[0]]
P,Q=projection(C,d),projection(D,e)
M=Q@P
v=gain(D,e)*(e@gain(C,d))-gain(C,d)
v=v/max(abs(s.prefix@v))
assert np.allclose(M@v,lam*v)
# Endow both investigators with the same spectrum; contrasts have one common physical solution.
# Shrink so the local inherited endpoint score certificate is at most one and |v_i|<=4.
v*=min(1,4/max(abs(v)))
trajectory=[]
ref=np.broadcast_to(s.mean,s.test.shape).copy()
altered=ref+v
for cycle in range(9):
    delta=altered-ref
    assert np.allclose(delta,(lam**cycle)*v)
    row=dict(round=cycle,endpoint_error=float(delta[0,0]),rmse=float(np.mean((ref[:,0]-s.test[:,0])**2)**.5))
    trajectory.append(row)
    for direction,g in [(d,gain(C,d)),(e,gain(D,e))]:
        for model in [ref,altered]:
            model+=np.outer((s.test-model)@direction,g)
C0=covariance(s.ids[:37])
eig=np.linalg.eigvalsh(C0)
assert eig[0]>0
radius=(C0[0,0]*(v@np.linalg.solve(C0,v)))**.5
r=dict(calibration_groups=[list(map(int,ix[:18])),list(map(int,ix[18:]))],pairs=[a,b],multiplier=lam,
       common_bound=float(radius),initial_path_bound=float(max(abs(s.prefix@v))),drift=v.tolist(),trajectory=trajectory)
(s.HERE/'switching.json').write_text(json.dumps(r,indent=2))
print(lam,a,b,r['initial_path_bound'],radius,trajectory)
pooled=np.broadcast_to(s.mean,s.test.shape).copy()
paired=pooled+v
for _ in range(8):
    for direction in [d,e]:
        for model in [pooled,paired]:
            model+=np.outer((s.test-model)@direction,gain(C0,direction))
r['common_eight']=dict(endpoint_error=float((paired-pooled)[0,0]),
                       rmse=float(np.mean((pooled[:,0]-s.test[:,0])**2)**.5))
assert abs(r['common_eight']['endpoint_error'])<=radius
(s.HERE/'switching.json').write_text(json.dumps(r,indent=2))
print(r['common_eight'])
