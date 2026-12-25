"""Partial identification of founder choice under a common private entry cost."""
import json,sys,hashlib
from pathlib import Path
from itertools import product
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-279'))
import locus
NAMES=[f'{a}/{b}' for a,b in product(['beneficiary','private','service'],repeat=2) if b!='service']
# First architecture is beneficiary design plus beneficiary authority.
def limits(tree,floor):
    # Every conservative scalar report falls in a constant-transcript cell.
    def nodes(t):
        return [] if t is None else [t[0]]+nodes(t[1])+nodes(t[2])
    reports=[floor]+[q+1 for q in nodes(tree) if floor<=q<100000]
    return sorted(set(locus.trace(tree,r)[1] for r in reports))

def values(train,held,rec,side,strategic,anchored=False):
    data=train[train.condition==side]
    cuts=np.unique(np.quantile(locus.orient(data.projected_outcome.to_numpy(),side),[.25,.5,.75]))
    others=held[held.condition!=side].sort_values('id')
    # The behavioral model grants calibrated expectations of the held menu
    # distribution to respondents, identically under all invitations.
    market=locus.market(locus.orient(others.iloc[1::2].settlement_offer.to_numpy(),side),side)
    judgment=np.array([.7*(4-30560/20000),.7*30560/20000])
    if side=='Defendant':judgment=judgment[::-1]
    rows=[]
    for row in held[held.condition==side].itertuples():
        g=int(np.searchsorted(cuts,locus.orient(row.projected_outcome,side)))
        f=locus.orient(row.settlement_accept,side)
        profiles=[]
        for name in NAMES:
            tree=rec['plans']['revision/'+name][g];end=name.split('/')[1]
            candidates=limits(tree,f) if strategic else [locus.trace(tree,f)[1]]
            choices=[market(q,end)[:2]-judgment for q in candidates]
            if anchored:
                # Model utility linear in favorable settlement above the subject's
                # own recorded reservation, zero on disagreement. Use study units.
                at_floor=(locus.orient(f,side)/20000 if side=='Plaintiff' else 4-locus.orient(f,side)/20000)
                for v,q in zip(choices,candidates):
                    v[1]-=market(q,end)[2]*(at_floor-judgment[1])
            selected=max(choices,key=lambda v:(round(v[1],12),-v[0]))
            profiles.append(selected)
        direct=market(f,'beneficiary')[:2]-judgment
        if anchored:direct[1]-=market(f,'beneficiary')[2]*(at_floor-judgment[1])
        profiles.append(direct)
        rows.append(profiles)
    return np.array(rows)

def audit(pay,monotone=False):
    n,m,_=pay.shape
    # Cost is common across architectures for a given respondent. Enter at equality.
    # Gains are rounded only for grouping numerical ties.
    returns=pay[:,:,0]; surplus=np.round(pay[:,:,1],12)
    def diff(x):return x[...,0,None]-x[...,1:]
    def gap(x):return float(np.min(diff(x)))
    common=[]
    for k in [0.]+[float(np.nextafter(x,np.inf)) for x in np.unique(surplus) if x>=0]:
        enter=surplus>=k
        if monotone and np.any(enter[:,1:] & ~enter[:,:1]):continue
        v=np.mean(returns*enter,axis=0)
        common.append((gap(v),k,v.tolist()))
    states=[];columns=[];indices=[];entered=[]
    for i in range(n):
        options={tuple(surplus[i]>=c) for c in [0.]+[np.nextafter(x,np.inf) for x in surplus[i] if x>=0]}
        if monotone:options={state for state in options if state[0] or not any(state[1:])}
        entry=np.array(sorted(options));entered.extend(entry)
        ds=diff(returns[i]*entry)
        states.append(ds);columns.extend(ds);indices.extend([i]*len(ds))
    M=len(columns);A=np.array(columns).T
    eq=coo_matrix((np.ones(M),(indices,range(M))),shape=(n,M+1)).tocsr()
    sol=linprog([0]*M+[-1],A_ub=np.column_stack((-A,np.full(m-1,n))),b_ub=np.zeros(m-1),
                A_eq=eq,b_eq=np.ones(n),bounds=[(0,None)]*M+[(None,None)],method='highs')
    assert sol.success
    dual=-sol.ineqlin.marginals*n
    upper=sum(np.max(s@dual) for s in states)/n
    assert abs(dual.sum()-1)<1e-8 and abs(upper-sol.x[-1])<1e-8
    realized=(A@sol.x[:-1])/n
    assert abs(min(realized)-upper)<1e-8
    lo=min(sum(min(s[:,j]) for s in states)/n for j in range(m-1))
    return dict(always_join=gap(returns.mean(axis=0)),zero_cost=next((v for v,c,t in common if c==0),None),
                common_min=min(common),common_max=max(common),heterogeneous_min=lo,
                heterogeneous_max=upper,upper_witness_margins=realized.tolist(),
                upper_entry_rates=(sol.x[:-1]@np.array(entered)/n).tolist(),dual=dual.tolist(),positive_surpluses=(surplus>0).sum(axis=0).tolist())
if __name__=='__main__':
    src=[locus.load(Path(sys.argv[1]),f[0]) for f in locus.FILES]
    archive=json.loads((HERE.parent/'cycle-279/results.json').read_text())
    assert [d[1] for d in src]==archive['hashes']
    out={}
    for i,(a,b) in enumerate([src,src[::-1]],1):
        for side in ['Plaintiff','Defendant']:
            k=f'{i}/{side}';rec=archive['runs'][k]
            for strategic in [False,True]:
                pay=values(a[0],b[0],rec,side,strategic)
                if not strategic:
                    old=[rec['scores']['revision/'+name+'/'+name.split('/')[1]][0] for name in NAMES]
                    assert np.allclose(np.diff(pay[:,:6,0].mean(axis=0)),np.diff(old))
                configurations={}
                for anchor in [False,True]:
                    costs=values(a[0],b[0],rec,side,strategic,True) if anchor else pay
                    for direct in [False,True]:
                        for monotone in [False,True]:
                            configurations[f'{anchor}/{direct}/{monotone}']=audit(costs if direct else costs[:,:6],monotone)
                # More demanding alternatives may condition hiring or abstention
                # on the published projection stratum, before seeing the private floor.
                pre=a[0][a[0].condition==side];test=b[0][b[0].condition==side]
                cuts=np.unique(np.quantile(locus.orient(pre.projected_outcome,side),[.25,.5,.75]))
                group=np.searchsorted(cuts,locus.orient(test.projected_outcome.to_numpy(),side))
                outside=np.zeros((len(costs),1,2));outside[:,:,1]=-1
                extended=np.concatenate([costs,outside],axis=1)
                conditional=[]
                for g in np.unique(group):
                    subset=extended[group==g]
                    row=audit(subset,True)
                    conditional.append(dict(n=len(subset),audit=row))
                configurations['contextual']=conditional
                out[k+'/'+str(strategic)]=configurations
    (HERE/'results.json').write_text(json.dumps(dict(architectures=NAMES+['recipient_choice'],runs=out),indent=2))
