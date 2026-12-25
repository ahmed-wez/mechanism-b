"""All fitted two-assay investigators and all terminal rules, with exact weight boundaries."""
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
import json
import numpy as np
from sklearn.datasets import load_wine

here=Path(__file__).resolve().parent
dataset=load_wine()
X=dataset.data
perm=np.random.default_rng(487).permutation(len(X))
train,valid,test=np.split(perm,[80,120])
med=np.median(X[train],axis=0)
bits=X>med
def enumerate_plans(target):
    features=[j for j in range(13) if j!=target]
    rows=[]
    actions=[]
    for root in features:
        options=[(j,v) for j in features if j!=root for v in range(4)]
        forecasts=np.array([np.where(bits[:,j],v>>1,v&1) for j,v in options],dtype=bool)
        allact=np.where(bits[:,root],forecasts[None,:,:],forecasts[:,None,:])
        actions.append(allact.reshape(-1,len(X)))
        rows.extend((root,*left,*right) for left in options for right in options)
    return np.array(rows),np.concatenate(actions)

def totals(A,truth,idx):
    return A[:,idx[truth[idx]]].sum(axis=1),A[:,idx[~truth[idx]]].sum(axis=1)

def run(target):
    plans,A=enumerate_plans(target)
    truth=bits[:,target]
    tp,fp=totals(A,truth,train)
    vtp,vfp=totals(A,truth,valid)
    etp,efp=totals(A,truth,test)
    def tie_choice(ids,weight):
        score=vtp[ids]-weight*vfp[ids]
        return int(ids[np.argmax(score)])
    indices=np.arange(len(plans))
    hset=indices[tp-4*fp==max(tp-4*fp)]
    h=tie_choice(hset,4)
    pset=indices[tp-fp==max(tp-fp)]
    p=tie_choice(pset,1)
    hybrid=tie_choice(hset,1)
    frozen=indices[np.all(plans[:,[0,1,3]]==plans[h,[0,1,3]],axis=1)]
    paired=indices[plans[:,1]==plans[:,3]]
    def choose(pool,weight):
        v=tp[pool]-weight*fp[pool]
        return tie_choice(pool[v==max(v)],weight)
    fixes=choose(frozen,1)
    static=choose(paired,4)
    def describe(i):
        return dict(plan=plans[i].tolist(),fit=[int(tp[i]),int(fp[i])],
                    validation=[int(vtp[i]),int(vfp[i])],test=[int(etp[i]),int(efp[i])])
    # The only lines that can be optimal at positive t have maximal TP for a given FP.
    # Intersections of these surviving lines contain all changes of optimum.
    def envelope(pool):
        tops={int(k):int(max(tp[pool[fp[pool]==k]])) for k in np.unique(fp[pool])}
        breaks={F(1),F(4)}
        for j,k in combinations(tops,2):
            t=F(tops[k]-tops[j],k-j)
            if 1<t<4 and tops[k]-k*t==max(b-f*t for f,b in tops.items()):
                breaks.add(t)
        bs=sorted(breaks)
        points=set(bs)|{(a+b)/2 for a,b in zip(bs,bs[1:])}
        onset=np.full(len(test),np.nan)
        by_weight=[]
        for t in sorted(points,reverse=True):
            val=tp[pool]*t.denominator-fp[pool]*t.numerator
            ids=pool[val==max(val)]
            may=A[ids][:,test].any(axis=0)
            # Closed inequalities include tie endpoints, so first possible at a breakpoint.
            onset[np.isnan(onset)&may]=float(t)
            by_weight.append(dict(t=str(t),n=len(ids),false_exposure=int(sum(may&~truth[test]))))
        return onset,by_weight
    full,branches=envelope(indices)
    leaf,leaves=envelope(frozen)
    incumbent=(~truth[test]) & (~A[h,test])
    def risk(g):
        return [None if np.isnan(a) else float(a) for a in g[incumbent]]
    return dict(target=dataset.feature_names[target],threshold=float(med[target]),
                n=len(A),h=describe(h),p=describe(p),hybrid=describe(hybrid),
                private_frozen=describe(fixes),nonadaptive=describe(static),
                h_opt_count=len(hset),h_opt_test_signatures=len(np.unique(A[hset][:,test],axis=0)),
                unsafe_denied_ids=test[incumbent].tolist(),closed_onset=risk(full),
                frozen_onset=risk(leaf),closed=branches,frozen=leaves,
                private_new_false=int(np.sum(~truth[test]&~A[h,test]&A[p,test])),
                geometry=[int(sum(incumbent & (np.nan_to_num(full)>np.nan_to_num(leaf)))),
                          int(sum(incumbent & (np.nan_to_num(full)<np.nan_to_num(leaf))))])
if __name__=='__main__':
    results=[run(t) for t in range(13)]
    (here/'results.json').write_text(json.dumps(results,indent=2))
    for i,r in enumerate(results):
        print(i,r['target'],r['h']['test'],r['p']['test'],r['hybrid']['test'],r['nonadaptive']['test'],r['geometry'],r['h_opt_test_signatures'])
