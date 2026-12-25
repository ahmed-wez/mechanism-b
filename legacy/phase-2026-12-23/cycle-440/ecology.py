"""Scientific design for private multiplicative growth, with a shared pilot and funded ports."""
from functools import cache
from itertools import product
from pathlib import Path
import sys,json
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-436'))
from science import build,laws,TABLES,COST
HERE=Path(__file__).resolve().parent
LIB=[]
for t in range(8):
    plans,f,_=build(t,1)
    fp,fn,reads=f.transpose(1,0,2)
    R=2-fp-fn-COST*reads  # one reserve unit plus accuracy less prepaid reads
    H=4*fp+fn+COST*reads
    LIB.append((plans,R,H,fp))
GAPS=[]


def optimize(R,q,ids):
    ids=np.asarray(ids)
    # A portfolio optimum has nonpositive directional derivatives toward every feasible row.
    active=[int(ids[np.argmax(np.log(R[ids])@q)])]
    for _ in range(len(ids)+1):
        A=R[active]
        if len(active)==1:w=np.ones(1)
        else:
            fit=minimize(lambda w:-np.log(w@A)@q,np.ones(len(A))/len(A),
              jac=lambda w:-(A@(q/(w@A))),bounds=[(0,1)]*len(A),
              constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones(len(A)))],
              method='SLSQP',options={'ftol':1e-14,'maxiter':300})
            assert fit.success
            w=fit.x
        wealth=w@A
        slope=R[ids]@(q/wealth)-1
        best=int(ids[np.argmax(slope)])
        if max(slope)<4e-7:
            GAPS.append(float(max(slope)))
            return float(np.log(wealth)@q),{i:float(v) for i,v in zip(active,w) if v>1e-11}
        assert best not in active
        active.append(best)
    raise ValueError('uncertified optimum')


@cache
def branch(history):
    mask=np.ones(256,dtype=bool)
    for site,obs in history:mask&=TABLES[:,site]==obs
    mass=laws@mask
    q=mass/mass.sum()
    scores=[]; policies=[]
    for plans,R,H,fp in LIB:
        idx=np.arange(len(R))
        P,pw=optimize(R,q,idx)
        hval=H@q
        eligible=idx[hval<=hval.min()+1e-11]
        Hlog,hw=optimize(R,q,eligible)
        mean=R@q
        avg,aw=optimize(R,q,idx[mean>=mean.max()-1e-11])
        single=float(max(np.log(R)@q))
        def hazard(w):return sum(v*(fp[i]@q) for i,v in w.items())
        scores.append((P,Hlog,avg,single,hazard(pw),hazard(hw)))
        policies.append({'P':pw,'H':hw,'mean':aw})
    divergence=sum(v*np.log(3*v) for v in q if v>0)
    return mass.mean(),np.r_[np.mean(scores,axis=0),divergence],policies


def results(tree):
    dist=[]
    def walk(h,node):
        if node is None:
            dist.append(branch(tuple(sorted(h)))[:2]);return
        site,lo,hi=node
        for obs,sub in enumerate((lo,hi)):walk(h+[(site,obs)],sub)
    walk([],tree)
    assert abs(sum(p for p,_ in dist)-1)<1e-9
    return sum(p*s for p,s in dist)


def main():
    families=[[None],[(i,None,None) for i in range(8)],
              [(i,(j,None,None),(k,None,None)) for i in range(8)
               for j,k in product(range(8),repeat=2) if i not in (j,k)]]
    payload={}
    for depth,trees in enumerate(families):
        mat=np.array([results(x) for x in trees])
        for label,col in [('growth',0),('information',6)]:
            ix=np.argmax(mat[:,col].round(12));tree=trees[ix]
            payload[f'{depth}_{label}']=tree
            print(depth,label,tree,*[round(float(v),9) for v in mat[ix]])
    hist={}
    for name,node in payload.items():
        def save(h,tr):
            if tr is None:
                key=str(tuple(sorted(h)))
                mass,scores,pol=branch(tuple(sorted(h)))
                hist[key]=dict(history=h,mass=mass,policies=pol)
            else:
                for v,child in enumerate(tr[1:]):save(h+[(tr[0],v)],child)
        save([],node)
    (HERE/'scientists.json').write_text(json.dumps(dict(trees=payload,leaves=hist),indent=1))
    print('maximum portfolio optimality gap',max(GAPS))


if __name__=='__main__':main()
