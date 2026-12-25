"""Learn a baseline assay, serialize it, and run it after an independent rebuild."""
import io,json
from itertools import combinations
from pathlib import Path
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

def learner():
    return make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=400))

def replicas(x,y,training,targets,groups,seed):
    rng=np.random.default_rng(seed);rows=[]
    for _ in range(48):
        # Retain each class while bootstrapping the labeled historical collection.
        fit=np.concatenate([rng.choice(ids,len(ids)) for c in np.unique(y)
                            if len(ids:=training[y[training]==c])])
        rows.append([learner().fit(x[fit][:,features],y[fit]).predict(x[targets][:,features])
                     for features in groups])
    return np.array(rows)

def histogram(outputs,probe):
    code=outputs[:,probe]@(3**np.arange(len(probe)))
    return np.bincount(code,minlength=3**len(probe))

def main():
    d=load_wine();x,y=d.data,d.target; ids=np.arange(len(y))
    pool,test=train_test_split(ids,test_size=50,stratify=y,random_state=167)
    train,bank=train_test_split(pool,test_size=32,stratify=y[pool],random_state=168)
    parent,child=train_test_split(train,test_size=48,stratify=y[train],random_state=169)
    assert len(np.unique(np.r_[parent,child,bank,test]))==len(y)
    base=[d.feature_names.index('ash')]
    folds=StratifiedKFold(4,shuffle=True,random_state=167)
    design={d.feature_names[i]:cross_val_score(learner(),x[parent][:,base+[i]],y[parent],cv=folds).mean()
            for i in range(x.shape[1]) if i not in base}
    added=max(design,key=design.get);groups=[base,base+[d.feature_names.index(added)],list(range(13))]
    targets=np.r_[bank,test]
    old=replicas(x,y,parent,targets,groups,167)
    new=replicas(x,y,child,targets,groups,168)
    # A single balanced-prior Bayes error is computable from counts. Break ties
    # by worst-class error, then by the public order of specimens.
    diagnostics=[]
    for length in [1,2]:
        policies=[]
        for probe in combinations(range(len(bank)),length):
            counts=np.array([histogram(old[:,s],probe) for s in (0,1)])
            decoding=np.where(counts[0]>counts[1],0,np.where(counts[1]>counts[0],1,.5))
            def errors(arr):
                h=np.array([histogram(arr[:,s],probe) for s in (0,1)])
                return np.array([h[0]@decoding,h[1]@(1-decoding)])/len(arr)
            err=errors(old)
            policies.append((err.mean(),err.max(),probe,decoding.tolist(),errors(new).tolist()))
        selected=min(policies,key=lambda v:v[:3])
        archive=json.dumps(dict(probe=selected[2],decoder=selected[3])).encode()
        proc=json.loads(archive)
        probe=proc['probe'];decoder=np.array(proc['decoder'])
        reads=[histogram(new[:,s],probe) for s in (0,1)]
        inherited=[reads[0]@decoder/len(new),reads[1]@(1-decoder)/len(new)]
        assert np.allclose(inherited,selected[4])
        oracle=.5*np.minimum(*reads).sum()/len(new)
        diagnostics.append(dict(length=length,candidates=len(policies),specimens=bank[probe].tolist(),
            transfer_bytes=len(archive),old_balanced_error=selected[0],new_errors=inherited,
            new_balanced_error=np.mean(inherited),random_design_error=np.mean([np.mean(v[4]) for v in policies]),
            same_probe_oracle_error=oracle,compiled=proc))
    scores=(new[:,:,len(bank):]==y[test]).mean(2)
    # Exercise the handoff: honest A applies its update; a shirking B may
    # retain the original A reader for inspection and then deliver its own middle.
    # Detach every array via a serialization boundary before external replay.
    def transmit(table):
        wire=io.BytesIO()
        np.save(wire,table)
        wire.seek(0)
        return np.load(wire)
    def transcript(inspection,product):
        return np.concatenate((inspection[:,:len(bank)],product),axis=1)
    early,middle,full=(new[:,i] for i in range(3))
    honest=transcript(early,transmit(middle))
    submitted=transcript(transmit(early),middle)
    checkpointed=transcript(middle,middle)
    assert np.array_equal(honest,submitted)
    assert np.all(np.any(honest!=checkpointed,axis=1))
    assert np.array_equal(transmit(honest),honest)
    routes=dict(comparisons=int(honest.size),submitted_distinct=int(np.any(honest!=submitted,axis=1).sum()),
                checkpoint_distinct=int(np.any(honest!=checkpointed,axis=1).sum()),
                external_replay_distinct=int(np.any(transmit(honest)!=honest,axis=1).sum()))
    deltas=np.diff(scores,axis=1)
    joint=(deltas>0).all(1)
    result=dict(routes=routes,added=added,cv_scores=design,mean_accuracy=scores.mean(0).tolist(),
        accuracy_by_replica=scores.tolist(),joint_increases=int(joint.sum()),assays=diagnostics,
        samples=dict(parent=len(parent),successor=len(child),bank=len(bank),evaluation=len(test),replicas=48))
    # For a random pair of independent uniform costs on the individually viable
    # rectangle, compute its AREA fraction excluded by cA+cB>deltaB. No cost prior is inferred.
    a,b=np.diff(scores.mean(0))
    if min(a,b)>0:
        excluded=1-b/(2*a) if a>=b else a/(2*b)
        result['aggregate_rectangle_excluded_fraction']=float(excluded)
        result['incremental_service']=[a,b]
    # A diagnostic and its economic use have distinct calibration targets.
    # Price and opportunity-cost examples depend only on parent commissioning data.
    prior_value=(old[:,:,:len(bank)]==y[bank]).mean(axis=(0,2))
    cost=np.diff(prior_value)/2
    assert (cost>0).all()
    prices=[];chance=[]
    for i in range(2):
        low,high=prior_value[i:i+2]
        transfer=(high-low+cost[i])/2
        price=(high+max(low,transfer))/2
        prices.append(price);chance.append(transfer/price)
    finance=[]
    for i in range(2):
        low=scores[:,i];high=scores[:,i+1]
        def margins(route):
            k=prices[route];q=chance[route]
            gain=q*k*((high>k).astype(int)-(low>k).astype(int))-cost[i]
            owner=(1-q)*high+q*np.maximum(high-k,0)-low
            return ((gain>0)&(owner>0))
        finance.append(dict(known_state_pass=int(margins(i).sum()),
                            other_state_pass=int(margins(1-i).sum())))
    obstruction=(cost.sum()>deltas[:,1]) & (deltas[:,0]>cost[0]) & (deltas[:,1]>cost[1])
    result['finance']=dict(parent_values=prior_value.tolist(),costs=cost.tolist(),option_price=prices,
                           option_probability=chance,by_state=finance,
                           individually_viable=int(np.all(deltas>cost,axis=1).sum()),
                           both_viable_and_obstructed=int(obstruction.sum()))
    Path('results.json').write_text(json.dumps(result,indent=2))
    print({k:v for k,v in result.items() if k not in ('accuracy_by_replica','cv_scores')})

if __name__=='__main__':main()
