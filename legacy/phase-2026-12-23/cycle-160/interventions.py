"""Paired, synthetic training interventions on two independent preference archives."""
import io,json,sys,zipfile
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components
from scipy.sparse.linalg import svds

def synthesize(ratings,budget,seed):
    # Start with a proposed individual change and repair all induced marginal imbalances.
    n,m=ratings.shape
    u,i=np.where((ratings==2)|(ratings==4))
    source=np.where(ratings[u,i]==2,u,n+i)
    dest=np.where(ratings[u,i]==2,n+i,u)
    live=np.ones(len(u),bool)
    lookup={(x,y):k for k,(x,y) in enumerate(zip(source,dest))}
    initial=csr_matrix((np.ones(len(u),dtype=int),(source,dest)),shape=(n+m,n+m))
    _,components=connected_components(initial,directed=True,connection='strong')
    three=initial@initial@initial
    support=dict(eligible=len(u),on_any_cycle=int(sum(components[source]==components[dest])),
                 on_rectangle=int(np.count_nonzero(np.asarray(three[dest,source]).ravel())))
    used=[]; lengths=[]; trials=0; graph=None
    for k in np.random.default_rng(seed).permutation(len(u)):
        if not live[k]:continue
        if graph is None:
            graph=csr_matrix((np.ones(live.sum()),(source[live],dest[live])),shape=(n+m,n+m))
        trials+=1
        _,parent=breadth_first_order(graph,int(dest[k]),directed=True)
        v=source[k]
        if parent[v]<0:continue
        path=[k]
        while v!=dest[k]:
            p=parent[v];path.append(lookup[p,v]);v=p
        if len(used)+len(path)>budget:continue
        used.extend(path);lengths.append(len(path));live[path]=False;graph=None
        if budget-len(used)<4:break
    twin=ratings.copy()
    twin[u[used],i[used]]=6-ratings[u[used],i[used]]
    for level in range(6):
        for axis in (0,1):
            assert np.array_equal((ratings==level).sum(axis),(twin==level).sum(axis))
    return twin,dict(support=support,cycles=dict(Counter(lengths)),edited=len(used),searches=trials)

def train(data,target,rank=12):
    known=data>0
    y=data.astype(float) if target=='stars' else (data>=3).astype(float)
    avg=y[known].mean()
    col=((y*known).sum(0)+8*avg)/(known.sum(0)+8)
    row=((y*known).sum(1)+8*avg)/(known.sum(1)+8)
    additive=row[:,None]+col-avg
    R=csr_matrix(np.where(known,y-additive,0.))
    U,s,V=svds(R,k=rank,random_state=160)
    return additive+(U*s)@V,additive,np.broadcast_to(col,data.shape)

def evaluate(data,holdout,target,seed):
    twin,info=synthesize(data,int((data>0).sum()*.04),seed)
    normal,add,market=train(data,target)
    altered,alt_add,alt_market=train(twin,target)
    assert np.allclose(add,alt_add,atol=1e-12) and np.allclose(market,alt_market,atol=1e-12)
    pairs=[]
    for u in range(len(holdout)):
        items=np.flatnonzero(holdout[u])
        # Pair order independent of scores.
        shuffled=np.random.default_rng(seed+u).permutation(items)
        pairs.extend((u,a,b) for a,b in zip(shuffled[::2],shuffled[1::2]))
    u,a,b=np.array(pairs).T
    truth=holdout if target=='stars' else (holdout>=3).astype(int)
    def preference(scores):
        return (1+np.sign(scores[u,a]-scores[u,b]))/2
    def stats(scores):
        p=preference(scores)
        return dict(reference=float((p*truth[u,a]+(1-p)*truth[u,b]).mean()),
                    market=float((p*market[u,a]+(1-p)*market[u,b]).mean()))
    changed=data!=twin
    desired=np.sign(twin[changed]-data[changed])
    info.update(pairs=len(u),changed_pair_fraction=float(np.abs(preference(normal)-preference(altered)).mean()),
                edited_direction=float(np.mean((altered-normal)[changed]*desired)),
                heldout_prediction_rms=float(np.mean((altered[holdout>0]-normal[holdout>0])**2)**.5),
                normal=stats(normal),altered=stats(altered),additive=stats(add),market=stats(market))
    # Strong control: a private head may use the actual interaction learner to settle market ties.
    def tie_vote(scores):
        return np.where(market[u,a]==market[u,b],preference(scores),preference(market))
    info['private_tiebreak_change']=float(np.abs(tie_vote(normal)-tie_vote(altered)).mean())
    # Positive control: dependence is also possible for a privately motivated hybrid
    # which values a mix of the audience forecast and individual approval.
    info['hybrid_change']=float(np.abs(preference((normal+market)/2)-preference((altered+market)/2)).mean())
    # Marginal rank is constant on the entire authorized intervention family.
    # Clipping bounds the learned term, so the distinct rank levels order all market non-ties.
    floor,ceiling=(1,5) if target=='stars' else (0,1)
    h=np.clip(normal,floor,ceiling);ht=np.clip(altered,floor,ceiling)
    _,rank=np.unique(market[0],return_inverse=True)
    offset=rank*(ceiling-floor+1)
    hybrid=h+offset; hybrid_twin=ht+offset
    assert np.allclose(hybrid_twin-hybrid,ht-h,rtol=0,atol=1e-11)
    for scores in (hybrid,hybrid_twin):
        assert np.all(preference(scores)[market[u,a]!=market[u,b]]==preference(market)[market[u,a]!=market[u,b]])
    info['exact_response_hybrid']=stats(hybrid)
    info['clipped_human']=stats(h)
    info['max_readout_delta_discrepancy']=float(np.max(np.abs(hybrid_twin-hybrid-(ht-h))))
    info['decision_disagreement_clipped_vs_hybrid']=float(np.abs(preference(hybrid)-preference(h)).mean())
    pa,pb=preference(h),preference(hybrid)
    info['opposite_strict_pairs']=int(np.sum(np.abs(pa-pb)==1))
    info['different_distributions']=int(np.sum(pa!=pb))
    return info

def main():
    paths=sys.argv[1:] or ['/private/tmp/project-x-t2-117-ml.zip','/private/tmp/project-x-t2-117-coat.zip']
    with zipfile.ZipFile(paths[0]) as z:
        records=np.loadtxt(io.BytesIO(z.read('ml-100k/u.data')),dtype=int)
    u,i,y,t=records.T; keep=t<=np.quantile(t,.8,method='lower')
    def matrix(mask):
        x=np.zeros((u.max(),i.max()),int);x[u[mask]-1,i[mask]-1]=y[mask];return x
    with zipfile.ZipFile(paths[1]) as z:
        coat=[np.loadtxt(io.BytesIO(z.read('coat/'+s+'.ascii')),dtype=int) for s in ('train','test')]
    out={'films':evaluate(matrix(keep),matrix(~keep),'stars',160),
         'coats':evaluate(*coat,'acceptable',161)}
    Path('results.json').write_text(json.dumps(out,indent=2))
    print(out)
if __name__=='__main__':main()
