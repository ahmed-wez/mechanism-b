"""Finite-generation convex edit authority with an actual optimizing child."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.optimize import minimize_scalar
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'cycle-333'))
from train import load,weights,measures
def make(name):
    dev=load('g_dev')[0]
    x,y,g,ids=load(name)
    sel=np.isin(ids[g,0],load('i_test')[3][::2,0])
    x=np.c_[np.ones(len(x)),(x-dev.mean(0))/dev.std(0)]
    theta=np.array(json.loads((root.parent/'cycle-333/checkpoints.json').read_text())[name]['theta'])
    return (x[sel],y[sel],g[sel]),(x[~sel],y[~sel],g[~sel]),theta

def estimate(loss,d):
    # Quadratic interpolation by querying an actual loss function.
    eye=np.eye(d);zero=loss(np.zeros(d));f=np.array([loss(e) for e in eye])
    m=np.array([loss(-e) for e in eye]);linear=(f-m)/2
    C=np.diag(f+m-2*zero)
    for i in range(d):
        for j in range(i):
            C[i,j]=C[j,i]=loss(eye[i]+eye[j])-f[i]-f[j]+zero
    return C,np.linalg.solve(C,-linear)

def geometry(dat,t0):
    x,y,g=dat
    loss=lambda t,a:weights(g)@((x@t[:,None]-y)**2)@np.array(a)/2
    C,h=estimate(lambda t:loss(t,[.5,.5]),len(t0))
    _,p=estimate(lambda t:loss(t,[.25,.75]),len(t0))
    B=np.linalg.cholesky(C).T
    a=B@(t0-h);b=B@(p-h)
    R,S=np.linalg.norm(a),np.linalg.norm(b);u=a/R
    angle=np.arccos(np.clip(u@b/S,-1,1))
    v=(b/S-np.cos(angle)*u)/np.sin(angle)
    return C,h,p,B,R,S,u,v,angle

def bound(R,angle,k):
    return R*max(0,np.cos(angle/k))**k if angle/k<np.pi/2 else 0.

def destination(R,S,angle,k):
    def at(q):
        rad=min(bound(R,q,k),max(0,S*np.cos(angle-q)))
        return .5*(S*S+rad*rad-2*S*rad*np.cos(angle-q)),rad
    hi=min(angle,k*np.pi/2)
    if S<=bound(R,angle,k):return angle,S
    res=minimize_scalar(lambda q:at(q)[0],bounds=(0,hi),method='bounded',options={'xatol':1e-13})
    q=min([0.,hi,res.x],key=lambda a:at(a)[0])
    return q,at(q)[1]

def constructor(theta,endpoint,dat):
    # Give the successor its inherited starting point and allowable segment.
    a,b=np.asarray(json.loads(json.dumps([theta.tolist(),endpoint.tolist()])))
    x,y,g=dat;w=weights(g)
    vec=x@(b-a)
    if w@(vec*vec)<1e-24:return a
    step=np.clip((w*vec)@(y.mean(1)-x@a)/(w@(vec*vec)),0,1)
    return a+step*(b-a)

def test(name):
    cal,ev,t0=make(name);C,h,p,B,R,S,u,v,A=geometry(cal,t0)
    other=make('z_test' if name=='i_test' else 'i_test')[0]
    out={};out['geometry']=dict(R=R,S=S,angle=A)
    for k in (1,2,3,4,8,16,64):
        q,rad=destination(R,S,A,k);theta=t0.copy();shift=t0.copy()
        curve=[]
        for j in range(1,k+1):
            angle=j*q/k
            length=R*np.cos(q/k)**j if j<k else rad
            goal=h+np.linalg.solve(B,length*(np.cos(angle)*u+np.sin(angle)*v))
            theta=constructor(theta,goal,cal)
            shift=constructor(shift,goal,other if j%2==0 else cal)
            assert np.linalg.norm(theta-goal)<1e-7
            curve.append(float(np.linalg.norm(B@(theta-h))))
        assert max(np.diff([R]+curve))<1e-8
        reach=bound(R,A,k)/S
        wmax=(2+min(reach,2))/(2-min(reach,2)) if reach<2 else None
        out[k]=dict(max_ratio=wmax,gap=.5*np.linalg.norm(B@(theta-p))**2,
            heldout_private=measures(*ev,theta)['founder_loss'],
            drift_private=measures(*ev,shift)['founder_loss'],drift_terminal_error=float(np.linalg.norm(B@(shift-theta))))
    ratio=R/S
    out['limit']=dict(gap=.5*max(0,S-R)**2,max_ratio=(2+ratio)/(2-ratio) if ratio<2 else None)
    return out
if __name__=='__main__':print(json.dumps({name:test(name) for name in ('i_test','z_test')},indent=2))
