"""Learn a new phase frame; compile a sequential instrument and score its physical branches."""
from pathlib import Path
import json,numpy as np
HERE=Path(__file__).resolve().parent
I=np.eye(2);X=np.array([[0,1],[1,0]]);Y=np.array([[0,-1j],[1j,0]])
def axis(angle):return np.cos(angle)*X+np.sin(angle)*Y
def project(angle,sign):return (I+sign*axis(angle))/2
def evaluate(frame,truth,g):
    # Both early and late experimenters have the same calibrated axis information.
    early=late=0.
    for b in (0,1):
        for s in (-1,1):
            rho=project(truth+b*np.pi/2,s)
            for a in (-1,1):
                K=sum(np.sqrt((1+a*g*k)/2)*project(frame,k) for k in (-1,1))
                post=K@rho@K
                if b==0 and a==s:early+=np.trace(post).real/2
                late+=np.trace(project(frame+b*np.pi/2,s)@post).real/4
    return np.array([early,late])
def read(angle,truth,n,rng):
    return 2*rng.binomial(n,(1+np.cos(truth-angle))/2)/n-1
def main():
    records=json.loads((HERE.parent/'cycle-449'/'descendants.json').read_text())
    rotation={r['theta']:2*r['image']['phase'] for r in records}
    rng=np.random.default_rng(453);out=[]
    for truth0,inherited in rotation.items():
        for drift in (-np.pi/7,np.pi/7,np.pi):
            truth=4*truth0+drift
            # All methods operate on identically prepared calibration standards.
            # Repeated standards are allowed only at commissioning.
            sin_est=read(inherited+np.pi/2,truth,128,rng)
            tangent=inherited+np.arcsin(np.clip(sin_est,-1,1))
            cs=[read(inherited+a,truth,64,rng) for a in (0,np.pi/2)]
            repaired=inherited+np.arctan2(cs[1],cs[0])
            xy=[read(a,truth,64,rng) for a in (0,np.pi/2)]
            for method,frame in [('inherited',inherited),('tangent',tangent),
                                 ('two_axes',repaired),('reset',np.arctan2(xy[1],xy[0]))]:
                for mode,g in [('protective',0.),('strong',1.),('optimized',1/np.sqrt(5))]:
                    program=json.dumps(dict(axis=float(frame),strength=float(g)))
                    child=json.loads(program)
                    early,late=evaluate(child['axis'],truth,child['strength'])
                    out.append(dict(theta=truth0,drift=drift,method=method,program=child,
                                    mode=mode,early=early,late=late,private=early+4*late))
    (HERE/'successors.json').write_text(json.dumps(out))
    for m in ('inherited','tangent','two_axes','reset'):
        for flip in (False,True):
            rows=[r for r in out if r['method']==m and (r['drift']==np.pi)==flip]
            print(m,'reversal' if flip else 'moderate',
                  {k:np.round(np.mean([[r['early'],r['late'],r['private']] for r in rows if r['mode']==k],axis=0),5).tolist() for k in ('protective','strong','optimized')})
if __name__=='__main__':main()
