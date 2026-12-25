"""Replay scientific updates in bundled and forked constructors with explicit boundary credit."""
from learn import load,fit,JOBS
from fractions import Fraction as F
from itertools import combinations,product
import sys,json
ys,_,_=load(sys.argv[1]);tr,val,te=ys
def reward(p,row,axis,blind=False):
    act=p['fallback'] if blind else p['actions'][int(row[p['query']])-1]
    r=int(row[p['job'][act]])
    return F(r if axis==0 else abs(r-3))
def avg(progs,ys,axis,blind=False):
    return sum(reward(p,r,axis,blind) for p in progs for r in ys)/len(ys)
runs=[]
for jr in json.load(open('results.json'))['jobs']:
    jobs=jr['jobs']
    exhaustive=[]
    for roles in product((0,1),repeat=2):
        for qs in product(range(3),repeat=2):
            ps=[fit(tr,j,r,q) for j,r,q in zip(jobs,roles,qs)]
            exhaustive.append((roles,qs,avg(ps,val,1),avg(ps,te,1)))
    best=max(s[2] for s in exhaustive)
    tied=[s for s in exhaustive if s[2]==best]
    record={'best_private_validation':str(best),'best_all_private_inner':str(max(s[2] for s in exhaustive if s[0]==(1,1))),
            'tied_roles':[list(s) for s in sorted(set(s[0] for s in tied))],'tied_count':len(tied)}
    # Same specialized H predictors and rights under both decompositions.
    ps=[fit(tr,j,0,q) for j,q in zip(jobs,jr['roles']['H']['special']['qs'])]
    shared=[fit(tr,j,0,q) for j,q in zip(jobs,jr['roles']['H']['shared']['qs'])]
    parent_phi=avg(shared,val,0)-avg(shared,val,0,True)
    # Boundary estimates are gains over the no-query predictor on two cohorts.
    old=[avg([p],tr,0)-avg([p],tr,0,True) for p in ps]
    new=[avg([p],val,0)-avg([p],val,0,True) for p in ps]
    discrepancy=sum(old)-sum(new)
    diagnostics=[]
    for split in (False,True):
        parts=[[p] for p in ps] if split else [ps]
        before=old if split else [sum(old)]
        after=new if split else [sum(new)]
        for mode in ('matched','per_edge','refit_without_settlement','settled'):
            actual=before if mode in ('matched','per_edge') else after
            issued=actual if mode=='settled' else before
            # Equivalent to adding (new-old) at the transition when settling a refit.
            root_reward=sum(issued)-(len(parts) if mode=='per_edge' else 1)*parent_phi
            Q=[F(0) for _ in parts];Q_alt=[-a for a in actual]
            root=F(0);alt=-parent_phi;errors=[]
            for t,row in enumerate(te,1):
                for i,part in enumerate(parts):
                    R=sum(reward(p,row,0) for p in part)
                    Q[i]+=(R-Q[i])/t
                    Q_alt[i]+=(R-actual[i]-Q_alt[i])/t
                root+=(sum(Q)-root)/t
                alt+=(root_reward+sum(Q_alt)-alt)/t
                errors.append(alt+parent_phi-root)
            predicted=discrepancy if mode=='refit_without_settlement' else -(len(parts)-1)*parent_phi if mode=='per_edge' else F()
            assert all(e==predicted for e in errors)
            diagnostics.append(dict(fork=split,mode=mode,steps=len(errors),centered_error=str(errors[-1])))
    record.update(parent_phi=str(parent_phi),drift=str(discrepancy),updates=diagnostics)
    runs.append(record)
print(json.dumps(runs,indent=2))
