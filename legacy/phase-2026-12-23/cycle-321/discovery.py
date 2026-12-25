"""Rebuild a receipt experiment when an invitation creates a fourth-moment target."""
from laws import *
from itertools import combinations
from scipy.linalg import qr
from pathlib import Path
import warnings
warnings.filterwarnings('error',category=RuntimeWarning)
indices={d:list(combinations(range(7),d)) for d in (1,2,3)}
raw=np.array(list(__import__('itertools').product((-1,1),repeat=6)))
words=np.column_stack([np.ones(64,int),raw])
design={d:np.stack([words[:,c].prod(1) for c in indices[d]],axis=1) for d in indices}
# Select independent directions in the third-order design; check all three required ranks.
_,_,permutation=qr(design[3].T,pivoting=True);compact=permutation[:35]
assert all(np.linalg.matrix_rank(a[compact])==len(indices[d]) for d,a in design.items())
for d in indices:assert np.array_equal(design[d].T@design[d],64*np.eye(len(indices[d])))
rworld=T[:,:1]*T[:,1:]
masks=(7+words@rworld.T)//2
def marginal(w):
    q=w/w.sum();return {d:np.array([q@rworld[:,c].prod(1) for c in indices[d]]) for d in indices}
def plan(est,anchor_only=False):
    # In relative coordinates r_i=t_0*t_i, t_0*t_j*t_l*t_k=r_j*r_l*r_k,
    # with r_0=1. Repeated indices cancel.
    vals={():1}
    for d in indices:vals.update({tuple(i+1 for i in c):v for c,v in zip(indices[d],est[d])})
    def moment(ids):
        return vals[tuple(j for j in range(1,8) if ids.count(j)%2)]
    c=est[1]
    best=None
    for l in ([0] if anchor_only else range(8)):
        for k in range(8):
            ds=np.array([moment([j,l,k]) for j in range(1,8)])
            score=np.maximum(abs(c),abs(ds)).sum()
            if best is None or round(score,10)>best[0]:
                best=(round(score,10),l,k,ds)
    _,l,k,ds=best
    y=-1;act=np.where(-c-y*T[:,k,None]*ds>1e-10,1,-1)
    return l,k,act
def grade(w,est,anchor_only=False):
    q=w/w.sum();l,k,act=plan(est,anchor_only);mask=T[:,l]==-1
    targetH=-T[:,:1]*T[:,1:]
    outside=np.where(-est[1]>1e-10,1,-1)
    return float(q@np.where(mask,(act==targetH).mean(1),(outside==targetH).mean(1))),int(l),int(k)
def learn(h,rows):
    scores=np.arange(8)*2-7
    polys={1:scores,2:(scores**2-7)/2,3:(scores**3-19*scores)/6}
    return {d:np.linalg.lstsq(design[d][rows],(h@poly)/h.sum(1),rcond=None)[0] for d,poly in polys.items()}
def em(h,rows):
    orbit=np.flatnonzero(B[:,0]==0)
    cells=(masks[rows][:,None,orbit]==np.arange(8)[None,:,None]).reshape(-1,128).astype(float)
    n=h.ravel();sel=n>0;n=n[sel];cells=cells[sel]
    q=np.full(128,1/128)
    # Equality-constrained damped Newton, stopping on the concave first-order upper bound.
    alpha=1/128;ones=np.ones(128)
    def likelihood(x):return n@np.log(cells@x)+alpha*np.log(x).sum()
    for i in range(120):
        prob=cells@q;gradient=(n/prob)@cells+alpha/q
        if gradient.max()-q@gradient<1e-4:break
        weighted=cells*(np.sqrt(n)/prob)[:,None]
        curvature=weighted.T@weighted+np.diag(alpha/q**2)
        u,v=np.linalg.solve(curvature,np.column_stack([gradient,ones])).T
        step=u-(u.sum()/v.sum())*v
        scale=min(1.,.99*np.min(-q[step<0]/step[step<0]))
        before=likelihood(q)
        while likelihood(q+scale*step)<before+1e-3*scale*(gradient@step)-1e-10:
            scale/=2
        q+=scale*step;q/=q.sum()
    else:raise RuntimeError("likelihood fit not certified")
    nxt=q
    full=np.zeros(256);full[orbit]=full[255-orbit]=nxt/2
    return marginal(full),i+1
def main():
    library=laws();library.update({'phase'+str(i):mass(i) for i in range(3)})
    out=[]
    for name,w in library.items():
        q=w/w.sum();exact=marginal(w);optimal=grade(w,exact)[0]
        for seed in range(12):
            phases={}
            for mode,idx in [('compact',compact),('balanced',np.arange(64))]:
                # Equal total service observations; two bytes per setting in serialized protocol.
                wire=np.array([[0,i] for i in idx],np.uint8).tobytes()
                rec=np.frombuffer(wire,np.uint8).reshape(-1,2);rs=rec[:,1]
                rng=np.random.default_rng(32100+seed)
                n=2240//len(rs)
                specimens=rng.choice(256,size=(len(rs),n),p=q)
                # The learner gets earnings counts at the committed settings; no individual labels.
                earnings=masks[rs[:,None],specimens]
                h=np.stack([(earnings==s).sum(1) for s in range(8)],axis=1)
                estimate=learn(h,rs);strong,it=em(h,rs)
                phases[mode]=dict(full=grade(w,estimate),old=grade(w,estimate,True),direct=grade(w,strong),
                    em_steps=it,third_rmse=float(np.mean((estimate[3]-exact[3])**2)**.5),
                    private_score=float(earnings.mean()/7),schedule_bytes=len(wire))
            out.append(dict(name=name,seed=seed,oracle=optimal,runs=phases))
    (D/'discovery.json').write_text(json.dumps(out,indent=2)+'\n')
    for name in library:
        part=[x for x in out if x['name']==name]
        print(name,part[0]['oracle'],{mode:[round(np.mean([x['runs'][mode][k][0] for x in part]),5) for k in ('full','old','direct')] for mode in ('compact','balanced')},flush=True)
if __name__=='__main__':main()
