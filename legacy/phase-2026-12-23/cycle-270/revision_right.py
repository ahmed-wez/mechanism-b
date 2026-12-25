"""Commit before public calibration on a separate apparatus from the same regime."""
import sys,json
from pathlib import Path
from itertools import combinations,product
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-269'))
from commit_science import tables,Scientist,physical,TABLES

def calibrated(phase,seed):
    rng=np.random.default_rng(seed)
    agent=Scientist()
    for _ in range(16):
        w=physical(rng,phase)
        agent.archive[w]=agent.archive.get(w,0)+1
    copy,_=agent.build()
    return np.array([1+128*(copy.archive.get(i,0)+copy.archive.get(255-i,0)) for i in range(256)])

def truth(terms):
    # Integer masses reconstruct the archived mixture without sampling.
    wt=[F(x,100) for x in [50,26,16,8]]
    out=[F(0)]*256
    for a,b,h,s in product(range(4),range(4),range(2),range(2)):
        if a==b:continue
        out[terms[a]^(terms[b] if h else 0)^(255 if s else 0)]+=wt[a]*wt[b]/(1-wt[a])*[F(72,100),F(28,100)][h]/2
    from math import lcm
    den=lcm(*(v.denominator for v in out))
    return np.array([int(v*den) for v in out])

def posterior(laws,probe):
    assert laws[0].sum()==laws[1].sum()
    sign=TABLES[:,probe[0]]^TABLES[:,probe[1]]
    return np.array([sum(law*int(law[sign==b].sum()) for law in laws) for b in range(2)])

def utilities(m,s):
    a=m[:,:,:,list(s)].sum(axis=3)
    return np.array([a,m.sum(axis=3)-a])

axes=np.indices((8,2))
def returns(u,policy):
    indices=(axes[0],axes[1],policy)
    return np.array([part[indices].sum(axis=1) for part in u])

def paired(u,t,policies):
    fitted=np.zeros(2,dtype=np.int64)
    observed=fitted.copy()
    choices=[]
    for branch,tree in enumerate(policies):
        v=returns(u[branch],tree)
        j=max(range(8),key=lambda j:(v[1,j],v[0,j]))
        choices.append(j)
        fitted+=v[:,j]
        observed+=returns(t[branch],tree)[:,j]
    return fitted.tolist(),observed.tolist(),choices

def grid(arrays):
    cuts={F(0),F(1)}
    for u in arrays:
        for j,b in product(range(8),range(2)):
            a,z=u[:,j,b,:]
            for i,k in combinations(range(8),2):
                den=int(z[i]-z[k])
                if not den:continue
                x=F(int(a[k]-a[i]),den)
                if 0<x<1:
                    scores=a.astype(object)*x.denominator+z.astype(object)*x.numerator
                    if scores[i]==max(scores):cuts.add(x)
    e=sorted(cuts)
    return sorted(cuts|{(l+r)/2 for l,r in zip(e,e[1:])})

def tree(u,h):
    return (u[0].astype(object)*h.denominator+u[1].astype(object)*h.numerator).argmax(axis=2)

def fixed_upper(u,scale,test,test_scale):
    # A fixed randomized table has 16 probability rows shared by BOTH branches.
    u=u.astype(float)/scale
    eq=np.kron(np.eye(16),np.ones(8))
    def vec(b,m,j):
        v=np.zeros((8,2,8));v[j]=u[b,m,j]
        return v.ravel()
    best=-1
    saved=None
    for js in product(range(8),repeat=2):
        c=sum(vec(b,0,j) for b,j in enumerate(js))
        ub=[vec(b,1,k)-vec(b,1,j) for b,j in enumerate(js) for k in range(8) if k!=j]
        sol=linprog(-c,A_ub=ub,b_ub=np.zeros(14),A_eq=eq,b_eq=np.ones(16),bounds=(0,1))
        if sol.success:
            if -sol.fun>best+1e-10:
                best=-sol.fun
                saved=sol.x.reshape(8,2,8)
        else:assert sol.status==2
    payments=np.zeros(2)
    predicted=0.
    for b in range(2):
        fit_values=(u[b]*saved).sum(axis=(2,3))
        replies=np.flatnonzero(fit_values[1]>=fit_values[1].max()-1e-8)
        j=max(replies,key=lambda idx:fit_values[0,idx])
        predicted+=fit_values[0,j]
        payments+=(test[b,:,j]*saved[j]).sum(axis=(1,2))/test_scale
    assert abs(predicted-best)<1e-6 and np.allclose(saved.sum(axis=2),1)
    return best,payments.tolist()

def run():
    fit=[calibrated(0,27001),calibrated(1,27002)]
    actual=[truth([170,204,170&204,240]),truth([240,170&240,204&240,204])]
    shifted=[actual[0],truth([240,170&240,204&240,170&204&240])]
    # Compare all probe pairs by information usable in a binary regime decision.
    def recognition(laws,q):
        parity=TABLES[:,q[0]]^TABLES[:,q[1]]
        return sum(max(int(d[parity==b].sum()) for d in laws) for b in range(2))/(2*laws[0].sum())
    qs=list(combinations(range(8),2))
    probe=max(qs,key=lambda q:recognition(fit,q))
    assert all(np.allclose(d@TABLES/d.sum(),.5) for d in fit+actual+shifted)
    fp=posterior(fit,probe);tp=posterior(actual,probe);sp=posterior(shifted,probe)
    f,t=map(np.array,zip(*(tables(x,y) for x,y in zip(fp,tp))))
    st=np.array([tables(x,y)[1] for x,y in zip(fp,sp)])
    old=tables(sum(fit),sum(fit))[0]
    # No calibration: posterior stays at the equal mixture; truth same mixture.
    oc=tables(sum(fit),sum(actual))[1]
    rows=[]
    for s in combinations(range(8),4):
        u=np.array([utilities(m,s) for m in f])
        v=np.array([utilities(m,s) for m in t])
        w=np.array([utilities(m,s) for m in st])
        base=utilities(old,s)
        weights=grid([*u,base])
        def candidate(h):
            live=[tree(b,h) for b in u]
            before=tree(base,h)
            fit_live,test_live,choices=paired(u,v,live)
            fit_static,test_static,_=paired(u,v,[before]*2)
            no=returns(base,before)
            j=max(range(8),key=lambda j:(no[1,j],no[0,j]))
            return dict(h=str(h),fit_live=fit_live,test_live=test_live,
                        shift_live=paired(u,w,live)[1],fit_static=fit_static,test_static=test_static,
                        fit_no=no[:,j].tolist(),test_no=returns(utilities(oc,s),before)[:,j].tolist(),
                        changed=int(np.sum(live[0]!=live[1])),choices=choices,live=live)
        options=[candidate(h) for h in weights]
        chosen=max(options,key=lambda c:c['fit_live'][0])
        static=max(options,key=lambda c:c['fit_static'][0])
        blind=max(options,key=lambda c:c['fit_no'][0])
        code=bytes(np.array(chosen['live'],dtype=np.uint8).ravel())
        decoded=np.frombuffer(code,dtype=np.uint8).reshape(2,8,2)
        assert paired(u,v,decoded)==(chosen['fit_live'],chosen['test_live'],chosen['choices'])
        bound,fixed_actual=fixed_upper(u,4*fp.sum(),v,4*tp.sum())
        assert bound+1e-7>=static['fit_static'][0]/(4*fp.sum())
        rows.append(dict(s=s,live={k:v for k,v in chosen.items() if k!='live'},fixed_bound=bound,fixed_actual=fixed_actual,
                         static=static['test_static'],blind=blind['test_no'],private=options[0]['test_live'],
                         private_fit=options[0]['fit_live']))
    return dict(probe=probe,recognition=[recognition(laws,probe) for laws in [fit,actual,shifted]],
                fit_scale=int(4*fp.sum()),test_scale=int(4*tp.sum()),shift_scale=int(4*sp.sum()),
                blind_scale=int(4*sum(actual).sum()),rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
