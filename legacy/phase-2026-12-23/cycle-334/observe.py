"""Infer the child's loss geometry from its choices, without asking for loss values."""
from itertools import product
from pathlib import Path
import json,numpy as np
from chain import make,weights,geometry,constructor,destination

def coefficients(d):
    a,b,c=d
    return np.array([a*a,b*b,c*c,2*a*b,2*a*c,2*b*c])
def query(dat,start,d):
    x,y,g=dat;w=weights(g);f=x@d
    return (w*f)@(y.mean(1)-x@start)/(w@(f*f))
directions=[np.array(d,dtype=float) for d in product((-1,0,1),repeat=3) if any(d) and next(v for v in d if v)!=-1]
def take(dat,start,order,prior_shapes=None):
    observations=[];used=[];raw=[]
    for k in order:
        d=directions[k];t=query(dat,start,d)
        row=np.r_[t*coefficients(d),d]
        observations.append(row);used.append(k);raw.append(float(t))
        if np.linalg.matrix_rank(observations,tol=1e-10)==8:break
    mat=np.array(observations)
    assert np.linalg.matrix_rank(mat,tol=1e-10)==8
    v=np.linalg.svd(mat,full_matrices=True)[2][-1]
    a,b,c,u,w,s=v[:6];C=np.array([[a,u,w],[u,b,s],[w,s,c]])
    scale=3/np.trace(C);C*=scale
    grad=v[6:]*scale
    assert np.linalg.eigvalsh(C).min()>0
    return C,start-np.linalg.solve(C,grad),used,raw

def main():
    out={}
    # On g develop the assay by observing isolated optimum choices, then choose
    # rank-increasing probes by pivoted QR; freeze the resulting schedule.
    from chain import load
    from scipy.linalg import qr
    x,y,g,_=load('g_dev');x=np.c_[np.ones(len(x)),(x-x.mean(0))/x.std(0)]
    t0=make('i_test')[2]
    rows=np.array([np.r_[query((x,y,g),t0,d)*coefficients(d),d] for d in directions])
    _,_,piv=qr(rows.T,pivoting=True)
    order=[int(i) for i in piv[:8]]
    Path('protocol.json').write_text(json.dumps(dict(order=order,directions=[directions[i].tolist() for i in order])))
    for name in ('i_test','z_test'):
        cal,ev,start=make(name)
        C,h,selected,ts=take(cal,start,json.loads(Path('protocol.json').read_text())['order'])
        true,H,P,B,R,S,a,b,A=geometry(cal,start)
        assert np.allclose(C,true*3/np.trace(true)) and np.allclose(h,H)
        # Private sponsor learns its own optimum on calibration data. At w=1.5
        # its optimum is a shorter vector toward the nominal w=3 optimum.
        w=1.5;p=h+2*(w-1)/(w+1)*(P-h);S0=S*2*(w-1)/(w+1)
        n=next(k for k in range(1,129) if A/k<np.pi/2 and R*np.cos(A/k)**k>=S0)
        # Reconstruct using only identified H model and privately learned p.
        W=np.linalg.cholesky(C).T
        v0=W@(start-h);z=W@(p-h);r=np.linalg.norm(v0);s=np.linalg.norm(z)
        u=v0/r;angle=np.arccos(np.clip(u@z/s,-1,1));v=(z/s-u*np.cos(angle))/np.sin(angle)
        payload=json.dumps(dict(t=start.tolist(),h=h.tolist(),W=W.tolist(),u=u.tolist(),v=v.tolist(),
                                    r=r,s=s,angle=angle,k=n,j=0))
        history=[]
        for _ in range(n):
            child=json.loads(payload);j=child['j']+1
            step=child['angle']/child['k']
            radius=child['s'] if j==child['k'] else child['r']*np.cos(step)**j
            goal=child['h']+np.linalg.solve(child['W'],radius*(np.cos(j*step)*np.array(child['u'])+np.sin(j*step)*np.array(child['v'])))
            t=constructor(np.array(child['t']),goal,cal)
            history.append(float(np.linalg.norm(W@(t-h))))
            child.update(j=j,t=t.tolist());payload=json.dumps(child)
        assert np.allclose(json.loads(payload)['t'],p)
        out[name]=dict(probes=len(ts),responses=ts,condition=np.linalg.cond(C),min_generations=n,loss_radii=history)
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
