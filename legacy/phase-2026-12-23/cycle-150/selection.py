"""Evaluate founder utility ambiguity on the archived T2-117 successor."""
import io
import json
import sys
import zipfile
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linprog

prior = Path(__file__).resolve().parents[1]/'cycle-117'
sys.path.insert(0,str(prior))
from ratings import build, DATA, METHODS, model, pred

def vote(scores):
    return (1+np.sign(scores[:,0]-scores[:,1]).astype(float))/2

def survival(counts, choices):
    # Expected counts of selected items at each frequency, including split ties.
    masses = np.bincount(counts[:,0],weights=choices,minlength=counts.max()+1)
    masses += np.bincount(counts[:,1],weights=1-choices,minlength=len(masses))
    return np.cumsum(masses[:0:-1])[::-1]/len(choices)

def run():
    blocks, cuts = build(DATA)
    x,stars,users,items,_ = blocks[4]
    with zipfile.ZipFile(DATA) as z:
        raw = np.loadtxt(io.BytesIO(z.read('ml-100k/u.data')),dtype=int)
    period=np.searchsorted(cuts,raw[:,3],side='left')
    def totals(mask):
        return np.bincount(raw[mask,1],minlength=1683)
    actual = np.zeros_like(items)
    for parity in (0,1):
        mask=users%2==parity
        actual[mask]=totals((period==4)&(raw[:,0]%2!=parity))[items[mask]]
    ckpt=torch.load(prior/'lineage.pt',weights_only=True)
    features=x[:,:,METHODS.index(ckpt['method'])]
    def learned(key):
        net=model(19)
        net.load_state_dict(ckpt[key])
        return vote(pred(net,features))
    recent=totals(period==3)[items]
    past=totals(period<4)[items]
    people=learned('human')
    policies={'human':people,'private_network':learned('private'),'recent':vote(recent),'shared_old_feature':vote(features[:,:,1]),
              'all_past':vote(past),'recent_tiebreak_human':np.where(recent[:,0]==recent[:,1],people,vote(recent))}
    lines={k:survival(actual,v) for k,v in policies.items()}
    # Independent direct threshold counts reproduce the histogram implementation.
    for k,v in policies.items():
        for t, observed in enumerate(lines[k],1):
            direct=np.mean(v*(actual[:,0]>=t)+(1-v)*(actual[:,1]>=t))
            assert abs(observed-direct)<1e-12
    k=len(lines['human'])
    # Equal increments within each unit define arbitrary utilities on counts 0..k.
    gaps=np.stack([lines['human']-line for name,line in lines.items() if name!='human'])
    def margin(concave):
        constraints=np.c_[-gaps,np.ones(len(gaps))]
        if concave:
            constraints=np.vstack([constraints,np.c_[np.diff(np.eye(k),axis=0),np.zeros(k-1)]])
        lp=linprog([0]*k+[-1],A_ub=constraints,b_ub=np.zeros(len(constraints)),
                   A_eq=[[1]*k+[0]],b_eq=[1],bounds=[(0,None)]*k+[(None,None)])
        assert lp.success
        return dict(margin=lp.x[-1],increments={str(i+1):v for i,v in enumerate(lp.x[:-1]) if v>1e-8})
    outcome={}
    for name,v in policies.items():
        curve=lines[name]-lines['human']
        outcome[name]=dict(stars=np.mean(stars[:,1]+v*(stars[:,0]-stars[:,1])),
            mean_count=lines[name].sum(),min_gain=curve.min(),max_gain=curve.max(),
            negative_thresholds=(np.where(curve < -1e-12)[0]+1).tolist(),gain_by_threshold=curve.tolist())
    # One uniformly sampled recipient per lineage; retain their entire actual block.
    # Sample every tie independently, integrating its distribution exactly.
    def cohort_law(v):
        laws=[]
        for user in np.unique(users):
            mass=np.array([1],dtype=object)
            flips=0
            offset=0
            for (a,b),prob in zip(actual[users==user],v[users==user]):
                if prob==1 or a==b:
                    offset+=a
                elif prob==0:
                    offset+=b
                else:
                    assert prob==.5
                    offset+=min(a,b)
                    gap=abs(a-b)
                    mass=np.pad(mass,(gap,0))+np.pad(mass,(0,gap))
                    flips+=1
            laws.append((offset,mass,flips))
        scale=max(f for _,_,f in laws)
        pooled=np.zeros(max(o+len(m) for o,m,_ in laws),dtype=object)
        for offset,mass,flips in laws:
            pooled[offset:offset+len(mass)]+=mass*(1<<(scale-flips))
        denom=len(laws)*(1<<scale)
        assert pooled.sum()==denom
        return pooled,denom
    pooled={name:cohort_law(v) for name,v in policies.items()}
    longest=max(len(m) for m,_ in pooled.values())
    denom=max(d for _,d in pooled.values())
    tails={name:np.cumsum(np.pad(m,(0,longest-len(m)))[::-1])[::-1][1:]  * (denom//d) for name,(m,d) in pooled.items()}
    assert all(x>=0 for x in tails["recent"]-tails["human"])
    tails={name:np.array(t/denom,dtype=float) for name,t in tails.items()}
    group_gaps=np.stack([tails[name]-tails['human'] for name in policies if name!='human'])
    group_stats={name:dict(min_gain=float(np.min(t-tails['human'])),max_gain=float(np.max(t-tails['human'])),
                           mean_total=float(t.sum())) for name,t in tails.items()}
    worst_for_private=np.max(group_gaps,axis=0)
    t=int(np.argmin(worst_for_private))
    result_group=dict(users=len(np.unique(users)),policies=group_stats,best_common_human_threshold=t+1,
                      human_margin=-worst_for_private[t],human_success=tails['human'][t])
    recent_catalog=totals(period==3)
    ranks=np.unique(recent_catalog,return_inverse=True)[1]
    assert ranks.max()<256
    packed=ranks.astype('uint8').tobytes()
    reloaded=np.frombuffer(packed,dtype=np.uint8).astype(int)
    assert np.array_equal(vote(reloaded[items]),policies['recent'])
    # Independent matched-user resampling diagnostic, conditional on fixed counts.
    v=policies['recent']-people
    per_pair=v[:,None]*((actual[:,0,None]>=np.arange(1,k+1)).astype(int)-
                        (actual[:,1,None]>=np.arange(1,k+1)).astype(int))
    _,ids=np.unique(users,return_inverse=True)
    by_user=np.zeros((ids.max()+1,k))
    np.add.at(by_user,ids,per_pair)
    freqs=np.random.default_rng(150).multinomial(len(by_user),np.full(len(by_user),1/len(by_user)),2000)
    replicates=(freqs@by_user)/(freqs@np.bincount(ids))[:,None]
    empirical=per_pair.mean(0)
    band=np.quantile(np.max(replicates-empirical,axis=1),.95)
    result=dict(catalog_bytes=len(packed),simultaneous_lower_min=empirical.min()-band,bootstrap_fraction_positive_everywhere=np.mean(replicates.min(1)>0),cohort=result_group,pairs=len(people),thresholds=k,policies=outcome,arbitrary=margin(False),concave=margin(True))
    Path('results.json').write_text(json.dumps(result,indent=2))
    print({name:(v['stars'],v['mean_count'],v['min_gain'],v['max_gain']) for name,v in outcome.items()})
    print(result['arbitrary'],result['concave'],result_group)
if __name__=='__main__':
    run()
