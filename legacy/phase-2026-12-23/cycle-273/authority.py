"""Exact minimum binding rights for a strategic scientific successor."""
import json,sys,itertools
from fractions import Fraction
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-271'))
import new_channel as lab

def design(u,v,h,diagnostic,den):
    a,b=u
    weighted=lab.policy(u,h)
    bound=lab.score(u,v,weighted)
    eligible=[(j,y) for j,y in np.ndindex(8,2) if a[j,y,weighted[j,y]]<max(a[j,y])]
    # All private-optimal choices have the same founder value at a node.
    # Lowest and highest beneficiary values suffice for inducibility.
    priv=a==a.max(axis=2,keepdims=True)
    low=np.where(priv,b,np.iinfo(np.int64).max).argmin(axis=2)
    high=np.where(priv,b,-1).argmax(axis=2)
    strongest={}
    offpath=[]
    adverse={}
    winners=[]
    zero=None
    for size in range(len(eligible)+1):
        for keep in itertools.combinations(eligible,size):
            lo,hi=low.copy(),high.copy()
            for node in keep:lo[node]=hi[node]=weighted[node]
            floor=lab.returns(u,lo)[1]; ceiling=lab.returns(u,hi)[1]
            founder=lab.returns(u,hi)[0]
            inducible=[j for j in range(8) if ceiling[j]>=max(np.delete(floor,j))]
            # Independent action-pair enumeration, with no reliance on the
            # vectorized extremes above. Enumerate both readouts per first probe.
            pairs=[]
            for k in range(8):
                allowed=[[weighted[k,y]] if (k,y) in keep else np.flatnonzero(priv[k,y]) for y in range(2)]
                pairs.append([(int(a[k,0,i]+a[k,1,l]),int(b[k,0,i]+b[k,1,l]))
                              for i,l in itertools.product(*allowed)])
            min_partner=[min(p[1] for p in row) for row in pairs]
            checked=max(f for k,row in enumerate(pairs) for f,g in row
                        if g>=max(min_partner[:k]+min_partner[k+1:]))
            target=max(inducible,key=lambda j:founder[j])
            assert checked==founder[target]
            tree=lo.copy();tree[target]=hi[target]
            j,fit,test=lab.score(u,v,tree)
            assert fit[0]==founder[target]
            if not size:zero=int(fit[0])
            # Evaluate the same table in a private delegate with a serialized
            # exception list and the shared choice of tie policy.
            packet=bytes(2*j0+y0 for j0,y0 in keep)
            external=low.copy()
            external[target]=high[target]
            for slot in packet:
                node=divmod(slot,2)
                external[node]=weighted[node]
            assert np.array_equal(tree,external)
            worst_best=-1
            for k in range(8):
                offered=floor.copy(); offered[k]=ceiling[k]
                worst_best=max(worst_best,int(min(founder[offered==offered.max()])))
            adverse[size]=max(adverse.get(size,-1),worst_best)
            rec=dict(nodes=keep,probe=j,fit=fit.tolist(),test=test.tolist(),tree=tree.tolist())
            if size not in strongest or fit[0]>strongest[size]['fit'][0]:strongest[size]=rec
            if fit[0]>zero:winners.append((keep,j,int(fit[0])))
            for k in inducible:
                if founder[k]>zero and all(site!=k for site,y in keep):
                    offpath.append((keep,k,int(founder[k])))
    def summarize(wins):
        if not wins:return None
        k=min(len(nodes) for nodes,j,f in wins)
        return dict(min_slots=k,solutions=sum(len(n)==k for n,j,f in wins))
    # Alternative institution: the reporter controls the four beneficiary
    # forecasts. It can invert them on other first probes at zero private cost.
    base_tree=low.copy()
    max_private=lab.returns(u,base_tree)[0]
    target=int(max_private.argmax())
    base_tree[target]=high[target]
    fitter=lab.returns(u,base_tree)
    beneficiary=den-fitter[1]
    beneficiary[target]=fitter[1,target]
    responses=np.flatnonzero(beneficiary==beneficiary.max())
    assert target in responses
    # If the partner owns its terminal decision it can undo predictable
    # inversions. Instead disclose the second reading only on the target.
    # Duplicating the first probe yields exactly the first-only forecast.
    first_only=np.array([b[k,:,k].sum() for k in range(8)])
    shared=[]
    disclosures=[]
    for k in range(8):
        offers=first_only.copy()
        offers[k]=lab.returns(u,high)[1,k]
        ties=np.flatnonzero(offers==offers.max())
        shared.append((int(max(max_private[ties])),int(min(max_private[ties]))))
        j=int(max(ties,key=lambda i:max_private[i]))
        tree=low.copy();tree[k]=high[k]
        outcome=lab.returns(v,tree)[:,j].tolist()
        if k!=j:outcome[1]=int(v[1,j,:,j].sum())
        disclosures.append(dict(announce=k,probe=j,test=outcome))
    return dict(disclosure=dict(fit=max(f for f,w in shared),worst=max(w for f,w in shared),selected=disclosures[max(range(8),key=lambda k:shared[k][0])]),
                gated_report=dict(fit=int(max_private[target]),worst=int(min(max_private[responses])),
                target=target),weight=str(h),eligible=eligible,bound=dict(probe=bound[0],fit=bound[1].tolist(),test=bound[2].tolist()),
                by_size=strongest,adverse=adverse,premium=summarize(winners),
                without_certificate=summarize([(n,j,f) for n,j,f in winners if not set(n)&diagnostic]),
                off_path=summarize(offpath))

def run():
    model=lab.Scientist()
    for phase in range(2):
        lab.commission(model,phase,17001+phase)
        model,_=model.build()
    prior,law=lab.weights(model),lab.exact_physical_weights()
    cal,log=lab.calibrate(56)
    assert cal==[56]
    fit,test=lab.extended(prior,law,lab.responses[cal[0]],lab.tables(prior,law))
    audit=json.loads((HERE.parent/'cycle-272/results.json').read_text())
    arr=[]
    for rec in audit:
        sites=rec['sites']
        cuts=rec.get('deployment_support',{}).get('certificate',[])
        diag={tuple(label[:2]) for _,label,_ in cuts}
        d=design(lab.utilities(fit,sites),lab.utilities(test,sites),Fraction(rec['h']),diag,int(4*prior.sum()))
        arr.append(dict(sites=sites,diagnostic=sorted(diag),**d))
    return dict(fit_den=int(4*prior.sum()),test_den=int(4*law.sum()),calibration_reads=len(log),rows=arr)
if __name__=='__main__':
    (HERE/'results.json').write_text(json.dumps(run()))
