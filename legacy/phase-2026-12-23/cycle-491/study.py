"""Independent physical reference, action-dependent measurement, and inherited experimental correction."""
import itertools
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
I=np.eye(2)
D=np.diag([1.2,.3])
parent_K=np.diag([.28,.10])
rotated=np.array([[.26,.11],[.11,.21]])
v=np.array([.6,.8])
standards=np.array([[0,0],[1,0],[0,1],[-1,0],[0,-1]],float)
def sense(x,target,K,M,gamma):
    force=x@K+gamma*(x@v)[...,None]**3*v
    energy=.5*np.sum(x*(x@K),axis=-1)+gamma*(x@v)**4/4
    return target+force@M.T,force,energy

def commission(target,K,M,gamma):
    measured,force,_=sense(standards,target,K,M,gamma)
    def volume(triple):
        a,b,c=triple
        return abs(np.linalg.det(force[[b,c]]-force[a]))
    tri=max(itertools.combinations(range(len(standards)),3),key=volume)
    a,b,c=tri
    estimate=np.linalg.solve(force[[b,c]]-force[a],measured[[b,c]]-measured[a]).T
    return dict(triangle=list(tri),map=estimate.tolist(),max_residual=float(abs(
        measured-measured[a]-(force-force[a])@estimate.T).max()))

def evaluate(targets,K,M,gamma,compiled,policy):
    x=np.broadcast_to([.35,-.4],targets.shape).copy()
    total_error=total_work=0.
    def update(x,y,f):
        if policy=='raw_private':return y
        if policy=='raw_protective':return y-f
        estimate=y-f@compiled.T
        if policy=='corrected_private':return estimate
        if policy=='corrected_protective':return estimate-f
        raise ValueError
    for _ in range(30):
        y,f,w=sense(x,targets,K,M,gamma)
        total_error+=.5*np.square(x-targets).sum(axis=1).mean()
        total_work+=w.mean()
        x+=.5*(update(x,y,f)-x)
    y,f,w=sense(x,targets,K,M,gamma)
    err=.5*np.square(x-targets).sum(axis=1).mean()
    proxy=.5*np.square(x-y).sum(axis=1).mean()
    return dict(reference_loss=err,ordinary_measurement_loss=proxy,work=w.mean(),
                protective_loss=err+w.mean(),accumulated_reference_loss=total_error,
                accumulated_work=total_work,terminal=x)

def direct(targets,K,M,gamma,protective):
    # Read the free unloaded reference; for the protective optimum solve the physical
    # first-order condition by Newton iteration using the supplied fixture mechanics.
    ref,_,_=sense(np.zeros_like(targets),targets,K,M,gamma)
    x=ref.copy()
    if protective:
        for _ in range(12):
            _,f,_=sense(x,targets,K,M,gamma)
            H=I+K+3*gamma*(x@v)[:,None,None]**2*np.outer(v,v)
            x-=np.linalg.solve(H,(x-ref+f)[...,None])[...,0]
    return x

def audit():
    transfer=commission(np.array([.21,-.47]),parent_K,I,0)
    legacy=commission(np.array([-.4,.15]),parent_K,D,0)
    (HERE/'handoff.json').write_text(json.dumps(dict(aligned_sensor=transfer,anisotropic_sensor=legacy),indent=2))
    maps=json.loads((HERE/'handoff.json').read_text())
    rng=np.random.default_rng(491)
    targets=rng.uniform(-1,1,(64,2))
    out={}
    for name,K,M,gamma,stored in [
            ('parent',parent_K,I,0,'aligned_sensor'),
            ('new_mechanics',rotated,I,.04,'aligned_sensor'),
            ('diagonal_lab',parent_K,D,0,'anisotropic_sensor'),
            ('rotated_lab',rotated,D,0,'anisotropic_sensor'),
            ('new_sensor',rotated,D,.04,'aligned_sensor')]:
        r={}
        fitted=np.array(maps[stored]['map'])
        new=commission(np.array([.15,-.23]),K,M,gamma)
        for policy in ['raw_private','raw_protective','corrected_private','corrected_protective','recommissioned_private','recommissioned_protective']:
            redo=policy.startswith('recommissioned')
            tag=policy.replace('recommissioned','corrected')
            with np.errstate(over='ignore',invalid='ignore'):
                res=evaluate(targets,K,M,gamma,np.array(new['map']) if redo else fitted,tag)
            action=res.pop('terminal')
            res['distance_to_intended_optimum']=float(abs(action-direct(targets,K,M,gamma,tag.endswith('protective'))).max())
            res['nonfinite_terminal_cases']=int((~np.isfinite(action).all(axis=1)).sum())
            r[policy]={k:(v if np.isfinite(v) else None) for k,v in res.items()}
        # Signed measured line integral around a triangle; exact for the affine bench.
        tri=standards[:3]
        readings,_,_=sense(tri,targets[0],K,M,gamma)
        r['triangle_integral']=float(sum((readings[j]+readings[(j+1)%3])@(tri[(j+1)%3]-tri[j])/2 for j in range(3)))
        r['setup']=new
        out[name]=r
    (HERE/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    for name,r in out.items():
        print(name,r['triangle_integral'],[(k,r[k]['reference_loss'],r[k]['protective_loss']) for k in ('raw_private','raw_protective','corrected_private','corrected_protective','recommissioned_private','recommissioned_protective')])
if __name__=='__main__':audit()
