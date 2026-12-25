"""Prospective one-bit retention, evaluated on a hidden, disjoint task menu."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-152'))
from inquiry import fit, ratings, shopping, stars

def history(mass,lik,qs,targets):
    L=lik[:,qs,:].transpose(1,2,0)
    pay=lik[:,targets,:]@stars
    joint=mass*L[:,None,:,None,:]*L[None,:,None,:,:]
    scores=(joint@pay).max(-1).sum(-1)
    for i in range(5):
        scores[i,i]=-np.inf
    first=scores.max(1).sum(1).argmax()
    second=scores[first].argmax(0)
    w=np.stack([joint[first,j,a] for a,j in enumerate(second)]).reshape(-1,4)
    action=(w@pay).argmax(1)
    assert np.isclose(w.sum(),1)
    return first,second,w,action

def pack(w,action,low):
    # Fit a weighted two-centroid code on each public-action branch.
    # Euclidean distance in predicted low-rating probabilities over the catalogue.
    gram=low@low.T/low.shape[1]
    code=np.zeros(len(w),dtype=int)
    for a in np.unique(action):
        ids=np.flatnonzero(action==a)
        cluster=w[ids]
        prob=cluster.sum(1)
        post=cluster/prob[:,None]
        base=post[0]
        dist=((post-base)@gram*(post-base)).sum(1)
        far=post[dist.argmax()]
        other=post[(((post-far)@gram)*(post-far)).sum(1).argmax()]
        centers=np.stack([far,other])
        for _ in range(50):
            delta=post[:,None,:]-centers
            label=((delta@gram)*delta).sum(-1).argmin(1)
            if len(set(label))<2:
                break
            updated=np.array([cluster[label==j].sum(0)/prob[label==j].sum() for j in range(2)])
            if np.allclose(updated,centers):
                break
            centers=updated
        code[ids]=label
    return code

def run():
    names=['reset','public','first_high','mean_high','retained_bit','external','full','late_query','deferred','private']
    records=[]
    deferrable=[]
    folds=np.array_split(np.random.default_rng(152).permutation(len(ratings)),5)
    for fold,test in enumerate(folds):
        train=np.concatenate([v for j,v in enumerate(folds) if j!=fold])
        mass,lik=fit(ratings[train],152+fold)
        low=lik[:,:,:2].sum(-1)
        counts=(shopping[train]>0).sum(0)
        for user in test:
            y=ratings[user]
            panel=np.random.default_rng(1000+int(user)).permutation(np.flatnonzero(y)).reshape(2,8)
            for i,initial in enumerate(panel):
                first,second,w,action=history(mass,lik,initial[:5],initial[5:])
                code=pack(w,action,low)
                reply=y[initial[first]]-1
                leaf=5*reply+y[initial[second[reply]]]-1
                public=action==action[leaf]
                def decode(bits):
                    return w[public&(bits==bits[leaf])].sum(0)
                responses=np.indices((5,5)).reshape(2,-1)
                weights=[mass,w[public].sum(0),decode(responses[0]>=2),decode(responses.sum(0)>=4),
                         decode(code),decode(code.copy()),w[leaf]]
                # Only now expose the later menu. A fresh measurement is allowed solely in the late comparator.
                fresh=panel[1-i,:5]
                later=panel[1-i,5:]
                W=weights[1]*lik[:,fresh,:].transpose(1,2,0)
                means=(W@low[:,later])/W.sum(-1,keepdims=True)
                j=np.argmax((W.sum(-1,keepdims=True)*means**2).sum((1,2)))
                weights.append(W[j,y[fresh[j]]-1])
                # For constant first actions the T2-152 compiler certifies zero inquiries.
                # Use those two saved reads after the second menu arrives; other episodes
                # use the literal two early observations and their single inherited bit.
                deferrable.append(bool(np.all(public)))
                if np.all(public):
                    channels=lik[:,fresh,:].transpose(1,2,0)
                    joint=mass*channels[:,None,:,None,:]*channels[None,:,None,:,:]
                    terms=((joint@low[:,later])**2).sum(-1)/joint.sum(-1)
                    reward=terms.sum(-1)
                    for h in range(5):
                        reward[h,h]=-np.inf
                    h=reward.max(1).sum(1).argmax()
                    answer=y[fresh[h]]-1
                    k=reward[h,:,answer].argmax()
                    weights.append(joint[h,k,answer,y[fresh[k]]-1])
                else:
                    weights.append(weights[3])
                prob=np.array([v/v.sum()@low[:,later] for v in weights])
                events=(y[later]<=2).astype(int)
                actions=np.r_[prob.argmin(1),counts[later].argmax()]
                prob=np.vstack([prob,prob[0]])  # private actuator has access to reset's calibrated forecasts
                rows=np.column_stack([((prob-events)**2).mean(1),events[actions],y[later[actions]],counts[later[actions]]])
                assert np.array_equal(rows[4],rows[5])
                records.append(rows)
    data=np.array(records).reshape(len(ratings),2,len(names),4).mean(1)
    samples=np.random.default_rng(153).multinomial(len(data),np.ones(len(data))/len(data),3000)/len(data)
    out={}
    for j,n in enumerate(names):
        gain=data[:,j,0]-data[:,4,0]
        out[n]=dict(zip(('brier','chosen_low','chosen_stars','private_count'),data[:,j].mean(0)))
        out[n]['brier_reduction_to_retained']=float(gain.mean())
        out[n]['paired_interval']=np.quantile(samples@gain,[.025,.975]).tolist()
    episode=np.array(records)[:,:,0]
    allow=np.array(deferrable)
    ref=episode[:,names.index('mean_high')]
    served=episode[:,names.index('deferred')]
    refused=np.where(allow,episode[:,names.index('public')],served)
    restored=(refused-served)[allow]
    initial=(ref-refused).sum()
    cutoff=float(-initial/restored.sum())
    order=np.cumsum(np.sort(restored))
    robust=np.flatnonzero(initial+order>0)
    diagnostic=dict(eligible=int(allow.sum()),independent_availability_break_even=cutoff,
                    minimum_served_for_positive_worst_subset=int(robust[0]+1) if len(robust) else None,
                    no_return_brier=float(refused.mean()),reference_brier=float(ref.mean()),
                    paired_deferred_gain_interval=np.quantile(samples@((ref-served).reshape(-1,2).mean(1)),[.025,.975]).tolist())
    Path('results.json').write_text(json.dumps(dict(policies=out,timing=diagnostic),indent=2))
    print(diagnostic)
    for n,row in out.items():
        print(n,*[round(float(v),5) for v in list(row.values())[:5]],row['paired_interval'])
if __name__=='__main__':
    run()
