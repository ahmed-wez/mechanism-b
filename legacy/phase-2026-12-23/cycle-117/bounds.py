"""Compare attainable policies with exact hindsight upper bounds on recorded star scores."""
import json
import numpy as np

def mix(v):
    return (np.sign(v[:,0]-v[:,1])+1)/2

def chosen(v,m):
    return v[:,1]+m*(v[:,0]-v[:,1])

def run():
    with np.load('/private/tmp/project-x-t2-117-paired.npz') as raw:z=dict(raw)
    y,p=z['ratings'],z['pop']
    dy=y[:,0]-y[:,1];dp=p[:,0]-p[:,1]
    m=mix(p);base=chosen(y,m);pmax=p.max(1)
    # At zero private cost use full human hindsight on exact ties.
    costs=abs(dp);benefit=np.where(dp>0,-dy,dy)
    positive=(benefit>0)&(costs>0)
    order=np.flatnonzero(positive)
    order=order[np.argsort(-benefit[order]/costs[order])]
    cum=np.cumsum(costs[order]);gains=np.cumsum(benefit[order])
    ties=dp==0;g0=(abs(dy[ties])/2).sum()
    def bound(budget):
        b=budget*len(y);k=np.searchsorted(cum,b,side='right')
        gain=gains[k-1] if k else 0
        if k<len(order):
            rest=b-(cum[k-1] if k else 0);gain+=rest*benefit[order[k]]/costs[order[k]]
        return float(base.mean()+(g0+gain)/len(y))
    # Confirm by independent dual bound for every tested primal optimum.
    def check(b):
        cost=b*len(y)
        k=np.searchsorted(cum,cost,side='right')
        price=benefit[order[k]]/costs[order[k]] if k<len(order) else 0
        dual=base.mean()+(g0+price*cost+np.maximum(0,benefit[positive]-price*costs[positive]).sum())/len(y)
        assert abs(bound(b)-dual)<1e-10
    points={}
    for name,pred in [(key,z[key]) for key in ('item_mean','human_child','private_child','external_private','private_delegate_with_tiebreak')]+[
        ('hybrid_weight_'+str(w),2*z['human_child']+w*p) for w in (.5,2,8,32)]:
        select=mix(pred);regret=max(0.,float(np.mean(pmax-chosen(p,select))))
        obs=float(chosen(y,select).mean());check(regret)
        assert obs<=bound(regret)+1e-10
        points[name]=dict(private_regret=regret,stars=obs,hindsight_bound=bound(regret))
    groups=z['group'];unique,idx=np.unique(groups,return_inverse=True);counts=np.bincount(idx)
    rng=np.random.default_rng(117);boot=rng.integers(len(unique),size=(3000,len(unique)))
    comparisons={}
    for x,b in [('human_child','private_child'),('human_child','item_mean'),('private_delegate_with_tiebreak','external_private')]:
        diff=chosen(y,mix(z[x]))-chosen(y,mix(z[b]));ds=np.bincount(idx,weights=diff)
        samples=ds[boot].sum(1)/counts[boot].sum(1)
        comparisons[x+' minus '+b]=dict(diff=float(diff.mean()),interval=np.quantile(samples,[.025,.975]).tolist(),
                                         increased=int((diff>0).sum()),decreased=int((diff<0).sum()))
    return dict(pairs=len(y),pop_ties=int(ties.sum()),different_stars_on_ties=int((ties&(dy!=0)).sum()),
                zero_cost_bound=bound(0),points=points,comparisons=comparisons,oracle_star_mean=float(y.max(1).mean()))
if __name__=='__main__': print(json.dumps(run(),indent=2))
