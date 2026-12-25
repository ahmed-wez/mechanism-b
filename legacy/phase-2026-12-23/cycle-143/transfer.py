"""Test an inherited record for multiple future service requests and new opportunities."""
import sys
from pairing import HERE,encode,np,json,norm
sys.path.insert(0,str(HERE.parent/'cycle-142'))
from curvature import previous,features,unpack,val,unit,D
def run(seed):
    h,b,A=previous(seed)
    _,sv,vt=np.linalg.svd(A,full_matrices=True)
    rank=(sv>1e-9).sum()
    U=vt[:rank].T;V=vt[rank:].T;K=U@U.T
    rng=np.random.default_rng(seed+700)
    F=np.linalg.qr(rng.normal(size=(D,D)))[0]
    Q=F@np.diag([.12,.20,.29,.47,.75])@F.T
    l=.35*b;scale=np.sqrt(l@l+2*np.trace(Q@Q));l/=scale;Q/=scale
    z=rng.normal(size=(256,D));obs=val(z,l,Q)+rng.normal(0,.12,len(z))
    L,E=unpack(np.linalg.lstsq(features(z),obs,rcond=None)[0])
    n=32000;z=rng.normal(size=(n,D));m=z@K
    g=(L+2*m@E)@V;g/=np.linalg.norm(g,axis=1)[:,None]
    axis=np.eye(3)[np.argmin(abs(g),axis=1)]
    t=np.cross(g,axis);t/=np.linalg.norm(t,axis=1)[:,None]
    base=np.stack([t,np.cross(g,t)],axis=2)
    base=V@base
    _,rot=np.linalg.eigh(base.transpose(0,2,1)@E@base)
    basis=base@rot
    X=np.einsum('ni,nij->nj',z-m,basis)
    # Fit three distinct service targets after the instrument basis has been fixed.
    H=np.stack([h,unit(rng.normal(size=D)),unit(rng.normal(size=D))],axis=1)
    cal=rng.normal(size=(256,D));fitted=np.linalg.lstsq(cal,cal@H+rng.normal(0,.12,(256,3)),rcond=None)[0]
    T=np.einsum('nij,ik->njk',basis,fitted)
    truth=(z-m)@H
    angle_mean,_=encode(X,rng.integers(0,2,n)*np.pi/2,8)
    a=.33301447938004364;bnd=1.8940670723411084
    mass=2*(norm.cdf(a)-.5+norm.sf(bnd));moment=2*(norm.pdf(0)-norm.pdf(a)+norm.pdf(bnd))
    mag=abs(X)
    balanced=np.sign(X)*np.where((mag<a)|(mag>bnd),moment/mass,(np.sqrt(2/np.pi)-moment)/(1-mass))
    qmat=basis.transpose(0,2,1)@Q@basis
    qlin=np.einsum('ni,nij->nj',l+2*m@Q,basis)
    zeros=np.zeros(n);out={}
    for mode,mean in [('none',np.zeros_like(X)),('coordinate',balanced),('angular',angle_mean),('analog',X)]:
        if mode=='analog':
            second=X[:,:,None]*X[:,None,:]-np.eye(2)
        else:
            second=np.zeros((n,2,2))
            if mode=='coordinate':
                second[:,0,1]=second[:,1,0]=np.prod(mean,axis=1)
        extra=np.sum(qlin*mean,axis=1)+np.einsum('nij,nij->n',second,qmat)
        # A new plane-local opportunity, evaluated separately from the original.
        cross=second[:,0,1]
        pred=np.einsum('ni,nik->nk',mean,T)
        decisions=np.argmax(pred**2,axis=1);idx=np.arange(n)
        gains=truth**2-(truth-pred)**2
        out[mode]=dict(tasks=gains.mean(0).tolist(),adaptive=float(gains[idx,decisions].mean()),
                       original_extra=float(np.mean(extra**2)),new_cross=float(np.mean(cross**2)),
                       payoff=float(np.mean(gains[idx,decisions])+.5*np.mean(extra**2)))
    return out
if __name__=='__main__':
    rows=[run(s) for s in (241000,242000,243000,244000)]
    (HERE/'transfer.json').write_text(json.dumps(rows,indent=2)+'\n')
    for k in rows[0]:print(k,{f:np.mean([r[k][f] for r in rows],axis=0) for f in rows[0][k]})
