"""Train a pair-design method on finite commissioning panels and evaluate unknown future sites."""
import json
import numpy as np
from research import laws,TABLES,programs,pairs,here
import itertools
def model(distributions):
    probs=np.array([distributions@(TABLES[:,i]==TABLES[:,j]) for i,j in pairs])
    scores=[];false=[]
    for t in range(8):
        pred=np.array([np.where(TABLES[:,i],b,a) for i,a,b in programs[t]])
        fp=((pred==1)&(TABLES[:,t]==0))@distributions.T
        fn=((pred==0)&(TABLES[:,t]==1))@distributions.T
        scores.append(1-fp-fn)
        false.append(fp)
    return probs,np.array(scores),np.array(false)
def compile_plan(m,targets,k):
    q,p,f=m
    w=p-(k-1)*f
    def leaf(mu):
        vals=w@mu
        ids=vals.round(12).argmax(axis=1)
        return np.mean(vals[targets,ids[targets]]),ids
    no,base=leaf(np.ones(3)/3)
    opts=[]
    for j,r in enumerate(q):
        a=leaf((1-r)/3); b=leaf(r/3)
        opts.append((a[0]+b[0],j,a[1],b[1]))
    v,j,a,b=max(opts,key=lambda x:round(x[0],12))
    return j,a,b,base
def evaluate(plan,m,targets):
    j,a,b,base=plan
    q,p,f=m
    return np.array([np.mean((1-q[j])*v[targets,a[targets]]+q[j]*v[targets,b[targets]]) for v in (p,f)]+
                    [np.mean(v[targets,base[targets]]) for v in (p,f)])
true=model(laws)
out=[]
for seed in range(32):
    rng=np.random.default_rng(42600+seed)
    samples=np.array([np.bincount(rng.choice(256,64,p=row),minlength=256) for row in laws])
    # Known random polarity justifies tying each panel and its complement.
    est=(samples+samples[:,::-1])/128
    learned=model(est)
    first=np.arange(0,8,2); later=np.arange(1,8,2)
    for k in [1,2]:
        inherited=compile_plan(learned,first,k)
        redesigned=compile_plan(learned,later,k)
        for name,plan in [('transfer',inherited),('redesign',redesigned)]:
            v=evaluate(plan,true,later)
            out.append(dict(seed=seed,k=k,method=name,pair=pairs[plan[0]],acc=v[0],fp=v[1],base_acc=v[2],base_fp=v[3]))
(here/'transfer.json').write_text(json.dumps(out,indent=2)+'\n')
for k in (1,2):
    for name in ('transfer','redesign'):
        rows=[r for r in out if r['k']==k and r['method']==name]
        gains=np.array([[r['acc']-r['base_acc'],r['fp']-r['base_fp']] for r in rows])
        gains_w=gains[:,0]-(k-1)*gains[:,1]
        print(k,name,'mean gain and change in FP',gains.mean(axis=0),'welfare gain range',gains_w.min(),gains_w.max(),
              'worse than no evidence',sum(gains_w< -1e-10))
