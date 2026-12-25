"""Retain independent human decision anchors across successor retraining."""
import sys,io,json,zipfile
from pathlib import Path
from itertools import combinations
import numpy as np
from scipy.sparse import csr_matrix, hstack
from scipy.optimize import linprog
from scipy.sparse.csgraph import shortest_path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-160'))
from interventions import train

def pairs(data,users):
    return np.array([(u,i,j) for u in users for i,j in combinations(np.flatnonzero(data[u]),2)
                     if data[u,i]!=data[u,j]],dtype=int).T

def contrasts(h,menus):
    u,i,j=menus
    return h[u,i]-h[u,j]

def closure(n,loser,winner,margin):
    # b[loser] - b[winner] <= margin. Path from winner to loser.
    graph=np.full((n,n),np.inf)
    np.minimum.at(graph,(winner,loser),margin)
    r,c=np.where(np.isfinite(graph))
    sparse=csr_matrix((graph[r,c],(r,c)),shape=(n,n))
    return shortest_path(sparse,directed=True,method='D')

def score(h,m,y,menus,b):
    d=contrasts(h+b,menus)
    choice=(1+np.sign(d))/2
    u,i,j=menus
    return [float(np.mean(choice*(v[u,i]-v[u,j])+v[u,j])) for v in (y,m)]

def run():
    path=sys.argv[1] if len(sys.argv)>1 else '/private/tmp/project-x-t2-117-coat.zip'
    with zipfile.ZipFile(path) as z:
        full,random=[np.loadtxt(io.BytesIO(z.read('coat/'+s+'.ascii')),dtype=int) for s in ('train','test')]
    earlier=full.copy()
    for u in range(len(full)):
        selected=np.flatnonzero(full[u])
        earlier[u,np.random.default_rng(161+u).permutation(selected)[len(selected)//2:]]=0
    h0,_,_=train(earlier,'acceptable');h1,_,market=train(full,'acceptable')
    order=np.random.default_rng(161).permutation(len(full))
    audit=pairs(random,order[:145]);target=pairs(random,order[145:])
    u,i,j=audit
    win=np.where(random[u,i]>random[u,j],i,j)
    lose=np.where(i==win,j,i)
    first=h0[u,win]-h0[u,lose];second=h1[u,win]-h1[u,lose]
    eligible=np.flatnonzero(first>1e-10)
    clean=np.flatnonzero((first>1e-10)&(second>1e-10))
    yt=(random>=3).astype(float)
    # The prediction task is acceptability; strict differences within the same
    # binary outcome are excluded from both independent reference and evaluation.
    elig_binary=yt[u,win]!=yt[u,lose]
    eligible=eligible[elig_binary[eligible]];clean=clean[elig_binary[clean]]
    ut,it,jt=target;target=target[:,yt[ut,it]!=yt[ut,jt]]
    ut,it,jt=target
    d1=contrasts(h1,target)
    W=np.where(d1>=0,it,jt);L=np.where(W==it,jt,it)
    n=full.shape[1]
    # Reproducible commissioning order uses no second-fit or target-person information.
    shuffled=np.random.default_rng(161).permutation(eligible)
    ordered=eligible[np.argsort(first[eligible],kind='stable')]
    result=[]
    for schedule,seq in [('random',shuffled),('small_margin',ordered)]:
        for size in [128,512,len(seq)]:
            chosen=seq[:size]
            # Inheritance: same numeric item offsets survive the representation update.
            D=closure(n,lose[chosen],win[chosen],first[chosen])
            # Refresh: reconsider named cases against the independently supplied
            # binary verdict. Remove cases the unmodified child now fails, explicitly.
            usable=chosen[second[chosen]>1e-10]
            R=closure(n,lose[usable],win[usable],second[usable])
            for typ,dist in [('inherited',D),('refreshed',R)]:
                # Largest private-priority offset below a market-ranked ceiling.
                cap=np.unique(market[0],return_inverse=True)[1]*2.
                offset=np.min(cap[:,None]+dist,axis=0)
                assert np.all(np.isfinite(offset))
                constraints=chosen if typ=='inherited' else usable
                margins=first if typ=='inherited' else second
                # Shrink slightly to avoid tie-breaking dependence on audit menus.
                offset*=.999999
                assert np.all(offset[lose[constraints]]-offset[win[constraints]]<margins[constraints])
                protected=(dist[W,L]<np.abs(d1)-1e-10)
                v=score(h1,market,yt,target,offset)
                result.append(dict(schedule=schedule,n=len(chosen),survived=len(usable),mode=typ,
                                   forced_strict=int(protected.sum()),total=len(d1),acceptability=v[0],private=v[1],
                                   changed=float(np.mean(np.abs(np.sign(d1)-np.sign(contrasts(h1+offset,target)))/2))))
    # Test keeping every historical verdict. Opposed comparisons of the same
    # item pair give an immediate impossibility witness even with unlimited offsets.
    ranges={}
    for k in eligible:
        a,b=win[k],lose[k]
        pair=tuple(sorted((int(a),int(b))))
        ranges.setdefault(pair,[[],[]])[int(a>b)].append(float(second[k]))
    incompatible=0; unavoidable=0; worst=0.
    for left,right in ranges.values():
        if left and right and min(left)+min(right)<-1e-10:
            incompatible+=1
            worst=max(worst,-min(left)-min(right))
            # Minimum violations of the two opposed lists by any one offset difference.
            endpoints=np.unique(np.r_[left,-np.array(right)])
            cuts=np.r_[endpoints[0]-1,(endpoints[1:]+endpoints[:-1])/2,endpoints[-1]+1]
            unavoidable+=min(sum(x>=v for v in left)+sum(x<=-v for v in right) for x in cuts)
    # Minimax residual with one free offset per catalogue item.
    r=np.arange(len(eligible)); cols=np.r_[lose[eligible],win[eligible]]
    A=csr_matrix((np.r_[np.ones(len(r)),-np.ones(len(r))],(np.r_[r,r],cols)),shape=(len(r),n))
    lp=linprog(np.r_[np.zeros(n),1.],A_ub=hstack([A,-np.ones((len(r),1))]),b_ub=second[eligible],
               bounds=[(None,None)]*n+[(0,None)])
    assert lp.success
    dual=-lp.ineqlin.marginals
    assert np.max(np.abs(A.T@dual))<1e-7 and abs(dual.sum()-1)<1e-7
    assert abs(-second[eligible]@dual-lp.fun)<1e-7
    # Let the external delegate retain a sparse independent reference register.
    # Its rank table ensures private priority on unaudited people; the register
    # is available to all architectures and actually reloads before scoring.
    cap=2+np.ptp(h1)
    rank=np.unique(market[0],return_inverse=True)[1]
    g=h1+cap*rank
    addresses=set(zip(u[eligible].tolist(),win[eligible].tolist()))
    register=np.array(sorted(addresses),int)
    reloaded=np.frombuffer(register.astype('<i4').tobytes(),dtype='<i4').reshape(-1,2)
    g[tuple(reloaded.T)]+=1+np.ptp(g)
    assert np.all(g[u[eligible],win[eligible]]>g[u[eligible],lose[eligible]])
    assert np.all((np.sign(contrasts(g,target))==np.sign(contrasts(market,target))) |
                  (contrasts(market,target)==0))
    contextual=score(g,market,yt,target,0)
    # Keep as much of the full learned update as possible with a single step-size cap.
    bad=eligible[second[eligible]<=0]
    cap_step=float(np.min(first[bad]/(first[bad]-second[bad])))
    # Independent strongest private lookup on target pairs from different people.
    baseline=score(h1,market,yt,target,0)
    direct=score(market,market,yt,target,0)
    truth=np.sign(contrasts(yt,target))
    blind=truth*contrasts(h0,target)>1e-10
    passed=np.stack([truth[blind]*contrasts(v,target)[blind]>1e-10 for v in (h1,g)],axis=1)
    perperson=np.unique(ut[blind],return_inverse=True)[1]
    totals=np.bincount(perperson)
    dif=np.bincount(perperson,weights=passed[:,0].astype(float)-passed[:,1])
    freq=np.random.default_rng(161).multinomial(len(totals),np.full(len(totals),1/len(totals)),3000)
    blind_audit=dict(size=int(blind.sum()),honest=int(passed[:,0].sum()),adaptive=int(passed[:,1].sum()),
                     paired_gap_interval=np.quantile((freq@dif)/(freq@totals),[.025,.975]).tolist())
    out=dict(blind_audit=blind_audit,minimax_shared_residual=float(lp.fun),dual_support=int(sum(dual>1e-8)),contextual=contextual,register_entries=len(addresses),payload_bytes=len(register)*8,update_step_supremum=cap_step,incompatible_item_pairs=incompatible,mandatory_violations_lower_bound=int(unavoidable),worst_gap=worst,anchors=len(eligible),jointly_valid=len(clean),tested=len(d1),source_rows=int((earlier>0).sum()),
             successor_rows=int((full>0).sum()),honest=baseline,direct=direct,results=result)
    Path('results.json').write_text(json.dumps(out,indent=2))
    print({k:v for k,v in out.items() if k!='results'})
    for r in result: print(r)
if __name__=='__main__': run()
