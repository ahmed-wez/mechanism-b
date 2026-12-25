"""Learn physical translations from paid readings, then compile paired decisions."""
import json,sys
from math import log2
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-288'))
from inheritance import collect,rebuild,Scientist,assay,plan,replay,exact_physical_weights
W=np.arange(256);pc=np.array([i.bit_count() for i in W.tolist()])
def discover(log):
    full=np.ones(256,int);partial=full.copy()
    loss=np.zeros((2,256));snap=[]
    for t,(m,v) in enumerate(log,1):
        for i,w in enumerate([full,partial]):
            q=np.bincount(W&m,weights=w,minlength=256)
            # Likelihood of the actual observed transcript under each translation mixture.
            loss[i]-=np.log2((q[v]+q[v^(W&m)])/(2*w.sum()))
        if m==255:full[v]+=256
        ok=(W&m)==v;partial[ok]+=256//sum(ok)
        if t in (36,72,108):
            cost=loss+np.r_[1, np.full(255,1+log2(255))]+1
            i,d=np.unravel_index(cost.argmin(),cost.shape)
            snap.append(dict(t=t,estimator=['complete','uniform_completion'][i],shift=int(d),
                             coded_bits=float(cost[i,d]),best_no_shift=float(cost[:,0].min()),
                             runner=float(np.sort(cost.ravel())[1]),rank_of_complement=int(1+sum(cost.min(axis=0)<cost[:,255].min()))))
    return snap
def package(source,shift):
    n=np.array([source.archive.get(i,0) for i in W]);a=Scientist()
    # Doubling the counts while keeping half a pseudocount per world per side
    # would change smoothing. Encode the true symmetrized integer *mass* below.
    mass=2+256*(n+n[W^shift])
    a.archive={int(i):int(x) for i,x in enumerate(mass)}
    a.votes=[x.copy() for x in source.votes]
    return a,1+256*mass
def compile_rule(scientist,d):
    tree=scientist.design();paths=[assay(tree,w) for w in range(256)]
    policy={}
    for w,(p,m) in enumerate(paths):
        v=w&m;alt,n=paths[w^d]
        # Require the involution to permute two entire observable leaves.
        other=(alt^d) if n==m else p
        acts=[]
        for f in (0,255):
            ref=p^f
            gain=(ref.bit_count()+(alt^f).bit_count()
                  -(other^f).bit_count()-(p^d^f).bit_count())
            acts.append((other^f) if n==m and gain>0 else ref)
        entry=(p,m,*acts)
        assert policy.setdefault((m,v),entry)==entry
    return [policy[m,w&m] for w,(p,m) in enumerate(paths)]
def score(rows,law):
    z=3*int(law.sum())
    out={}
    for name in ['faithful','paired']:
        c=errors=fail=0;dist=np.zeros((3,256),dtype=np.int64)
        for w,(p,m,a,b) in enumerate(rows):
            for cue,f in enumerate((0,255,255)):
                act=p^f if name=='faithful' else (b if f else a)
                e=w^f^act;n=int(law[w]);dist[cue,e]+=n
                c+=n*(20*(8-(p^w).bit_count())+5*(8-act.bit_count())-3*m.bit_count())
                errors+=n*e.bit_count();fail+=n*(e.bit_count()>2)
        out[name]=dict(cash=c/(20*z),lifetime=c/(20*fail),errors=errors/z,fail=fail/z)
        if name=='faithful':base=dist
        else:out['cue_error_tv']=float(np.abs(dist-base).sum())/(2*z)
    return out
def run():
    stages=collect();out=[]
    for s in stages:
        selection=discover(s['log'])[-1];d=selection['shift']
        src=rebuild(s['log'],selection['estimator'],s['votes'])
        sym,mass=package(src,d);law=exact_physical_weights()
        r=dict(selection=selection,exact_target_symmetry=bool(np.array_equal(law,law[W^d])),designs={})
        for k,a in [('inherited',src),('replanned',sym)]:
            pol=compile_rule(a,d)
            r['designs'][k]=dict(fitted=score(pol,mass),deployment=score(pol,law),
                                  leaves=sorted({(m,w&m,p,a0,a1) for w,(p,m,a0,a1) in enumerate(pol)}))
        # Share the symmetry-corrected science with the unrestricted private solver.
        pol,val,_,_=plan(sym,False,False)
        r['joint_private']=dict(fitted=val,held=replay(pol,law))
        out.append(r)
    return out
if __name__=='__main__':
    r=run();(HERE/'results.json').write_text(json.dumps(r,indent=2)+'\n')
    for s in r:
        print(s['selection'],s['exact_target_symmetry'])
        for k,v in s['designs'].items():print(k,v['fitted'],v['deployment'])
        print(s['joint_private'])
