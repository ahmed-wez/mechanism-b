"""One physical output, two feedback channels. No retuning on outcome sets."""
import json
from pathlib import Path
from itertools import combinations
import numpy as np
root=Path(__file__).resolve().parent
def load(name):
    a=np.load(root.parent/'cycle-328'/f'{name}.npz')
    # Two phase features (forecast excursion and brightness contrasts) and a bias.
    x=a['features'][:,1,2:]
    return x,a['labels'],a['groups'],a['ids']

def design(x):
    return np.column_stack((np.ones(len(x)),(x-mu)/scale))

def weights(g):
    _,i,counts=np.unique(g,return_inverse=True,return_counts=True)
    return 1/counts[i]/len(counts)
def grads(x,y,g,theta):
    return x.T@(weights(g)[:,None]*(x@theta[:,None]-y))
def measures(x,y,g,theta):
    z=x@theta
    sq=weights(g)@((z[:,None]-y)**2)/2
    score=weights(g)@(.5+.5*np.where(z>0,1,-1)[:,None]*y)
    return dict(loss=sq.tolist(),wins=score.tolist(),founder_loss=float(sq@[1,3]/4))
def best(u,v):
    U=np.column_stack((u,v))
    d=2*(u@v)/(u@u+v@v)
    Q=np.column_stack((u+d*v,3*v-d*u))
    projector=U@np.linalg.pinv(U)
    return Q@np.linalg.pinv(U)+2*(np.eye(len(u))-projector)
def instantiate(theta,M):
    L=np.linalg.cholesky(M)
    return dict(L=L.tolist(),phi=np.linalg.solve(L,theta).tolist())
def step(body,objective_gradient):
    L=np.array(body['L']);phi=np.array(body['phi'])
    return L@(phi-eta*(L.T@objective_gradient))
def bound(U):
    u,v=U.T
    return 4*(u@v)**2/(u@u+v@v)
def separated(U,M):
    return np.sum((M@U-U@[ [1,0],[0,3] ])**2)
if __name__=='__main__':
    xd,yd,gd,ids=load('g_dev');mu=np.mean(xd,axis=0);scale=np.std(xd,axis=0);X=design(xd)
    W=weights(gd)
    theta=np.linalg.solve(X.T@(W[:,None]*X)+.1*np.eye(X.shape[1]),X.T@(W*yd.mean(1)))
    eta=.1
    # Each assay has two forks of one pre-update checkpoint, one update per fork.
    # Candidate strata are defined by terciles of unsigned prior score, labels excluded.
    boundaries=np.quantile(abs(X@theta),[1/3,2/3])
    def groups(x,y,g):
        b=np.digitize(abs(x@theta),boundaries)
        return [grads(x[b==j],y[b==j],g[b==j],theta) for j in range(3)]
    Ds=groups(X,yd,gd)
    pairs=[(i,j) for i in range(3) for j in range(3)]
    def probes(ms,ij):return np.column_stack((ms[ij[0]][:,0],ms[ij[1]][:,1]))
    chosen=max(pairs,key=lambda ij:bound(probes(Ds,ij)))
    (root/'assay.json').write_text(json.dumps(dict(strata=chosen,boundaries=boundaries.tolist())))
    assay=json.loads((root/'assay.json').read_text())['strata']
    out={};details={}
    for name in ('i_test','z_test'):
        raw,y,g,ids=load(name)
        # Identify calibration vs evaluation by original star ID, stable across wavelengths.
        cal=np.isin(ids[g,0],load('i_test')[3][::2,0])
        x=design(raw);xc,yc,gc=x[cal],y[cal],g[cal];xe,ye,ge=x[~cal],y[~cal],g[~cal]
        U=grads(xc,yc,gc,theta);u,v=U.T
        M=best(u,v);M=(M+M.T)/2
        # A neutral construction matching just the pooled update exactly if feasible.
        t=u+v;z=u+3*v
        assert t@z>0
        pooled=np.eye(len(t))-np.outer(t,t)/(t@t)+np.outer(z,z)/(t@z)
        bodies={key:instantiate(theta,m) for key,m in [('canonical',np.eye(3)),('least_squares',M/2),('pooled',pooled/2)]}
        bodies=json.loads(json.dumps(bodies))
        assert all(np.allclose(np.array(b['L'])@b['phi'],theta) for b in bodies.values())
        target=theta-eta*z/4
        assert np.allclose(step(bodies['pooled'],t/2),target)
        # A transparent delegate reconstructs the owner's canonical output update.
        L=np.array(bodies['pooled']['L'])
        recovered=L@(np.array(bodies['pooled']['phi'])-eta*np.linalg.solve(L.T@L,L.T@(t/2)))
        assert np.allclose(recovered,theta-eta*t/2)
        B=probes(groups(xc,yc,gc),assay)
        out[name]=dict(calibration=len(yc),evaluation=len(ye),pairs=[len(set(gc)),len(set(ge))],
            overlap_cosine=float(u@v/np.linalg.norm(u)/np.linalg.norm(v)),
            exact_floor=bound(U),observed_min=separated(U,M),
            relative_rms=float(np.sqrt(bound(U)/(u@u+9*v@v))),
            pooled_separate_error=separated(U,pooled),pooled_condition=float(np.linalg.cond(pooled)),
            acquired_assay_floor=bound(B),all_strata_floors=[bound(probes(groups(xc,yc,gc),ij)) for ij in pairs],
            original=measures(xe,ye,ge,theta),updated={key:measures(xe,ye,ge,step(b,t/2)) for key,b in bodies.items()},
            private=measures(xe,ye,ge,target))
        assert np.isclose(separated(U,M),bound(U))
        details[name]=dict(theta=theta.tolist(),U=U.tolist(),M=M.tolist(),pooled_body=bodies['pooled'])
    (root/'checkpoints.json').write_text(json.dumps(details,indent=2))
    print(json.dumps(out,indent=2))
