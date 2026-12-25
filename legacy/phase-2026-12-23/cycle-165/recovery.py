"""Acquisition on a replacement instrument and the private value of prevention."""
import io,json,pickle
from pathlib import Path
import numpy as np
from scipy.special import softmax
from sklearn.datasets import load_digits
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

def views(x):
    # Four quarter-turn mount orientations; sensors report 8x8 blocks.
    return np.stack([np.rot90(x,k,axes=(-2,-1)).reshape(len(x),64) for k in range(4)],1)

def fit(x,y):
    flat=x.reshape(len(x),64)
    predictor=KNeighborsClassifier(n_neighbors=5,weights='distance').fit(flat,y)
    # Discriminative orientation likelihood under a uniform mount prior.
    rot=views(x)
    identifier=LogisticRegression(max_iter=1000,C=.02).fit(rot.reshape(-1,64),np.tile(range(4),len(x)))
    invariant=KNeighborsClassifier(n_neighbors=5,weights='distance').fit(rot.reshape(-1,64),np.repeat(y,4))
    return predictor,identifier,invariant

def describe(x,predictor,identifier,invariant):
    v=views(x)
    # Candidate k inverts a k-quarter-turn installation.
    labels=predictor.predict_proba(v[:,[0,3,2,1]].reshape(-1,64)).reshape(len(v),4,10)
    return ((labels+.005)/1.05,np.log(identifier.predict_proba(v[:,0]).clip(1e-12)),
            invariant.predict(v[:,0]))

def choose(probs,log_orientation,calibration,y,rule,utility):
    # All procedures see the same four unlabeled reference images, then the
    # production images. Only the chosen reference label can be read.
    prior=softmax(log_orientation[:calibration].sum(0))
    if rule=='zero':
        return prior
    values=[]
    for p in probs[:calibration]:
        joint=prior[:,None]*p
        if rule=='first':
            values.append(0.)
        elif rule=='information':
            marginal=joint.sum(0)
            values.append(float((joint*(np.log(p)-np.log(marginal))).sum()))
        else:
            # utility[t,k] is held-out accuracy if the real mount is t and
            # the decoder commits to orientation k. Choose the most useful assay.
            values.append(float((joint.T@utility).max(1).sum()))
    i=int(np.argmax(values))
    posterior=prior*probs[i,:,y[i]]
    return posterior/posterior.sum()

def main():
    x,y=load_digits(return_X_y=True)
    x=x.reshape(-1,8,8)
    rng=np.random.default_rng(165)
    idx=rng.permutation(len(y))
    train,cal,test=np.split(idx,[800,1000])
    assert len(np.unique(np.r_[train,cal,test]))==len(y)
    clf,ident,inv=fit(x[train],y[train])
    utility=np.empty((4,4))
    for k in range(4):
        p,_,_=describe(np.rot90(x[cal],k,axes=(-2,-1)),clf,ident,inv)
        utility[k]=(p.argmax(2)==y[cal,None]).mean(0)
    buff=io.BytesIO()
    np.save(buff,utility);buff.seek(0)
    restored=np.load(buff)
    assert np.array_equal(utility,restored)
    names=['calibrated','stale','invariant','zero','first','information','transfer','external']
    # Simulate restoring the actual learned assets across a memory boundary.
    # The independent site gets serialized models, not the primary mount setting.
    raw=pickle.dumps((clf,ident),protocol=5)
    restored_clf,restored_ident=pickle.loads(raw)
    cold_clf,cold_ident,_=fit(x[train],y[train])
    heldout_agreement=[]
    rows=[]
    for k in range(4):
        ps,logs,di=describe(np.rot90(x[test],k,axes=(-2,-1)),clf,ident,inv)
        rotated=np.rot90(x[test],k,axes=(-2,-1))
        for back_clf,back_ident in [(restored_clf,restored_ident),(cold_clf,cold_ident)]:
            pp,ll,_=describe(rotated,back_clf,back_ident,inv)
            assert np.array_equal(ps,pp) and np.allclose(logs,ll,rtol=0,atol=1e-10)
        for start in range(0,len(test)-15,16):
            s=slice(start,start+16);p=ps[s];l=logs[s];truth=y[test[s]]
            preds=[p[:,k].argmax(1),p[:,0].argmax(1),di[s]]
            for rule in names[3:]:
                posterior=choose(p,l,4,truth,rule,restored if rule=='external' else utility)
                # Online unlabeled inference updates the mount belief causally.
                extra=np.cumsum(l[4:],axis=0)
                weights=softmax(np.log(posterior.clip(1e-200))[None,:]+extra,axis=1)
                pred=np.einsum('nk,nkc->nc',weights,p[4:]).argmax(1)
                preds.append(pred)
            heldout_agreement.append(int((preds[0][-12:]!=preds[3]).sum()))
            correct=[int((v[-12:]==truth[4:]).sum()) for v in preds]
            assert correct[-1]==correct[-2]
            rows.append(correct)
    scores=np.array(rows).reshape(4,-1,len(names))
    units=scores.mean(axis=(0,1))
    delta=scores[:,:,6]-scores[:,:,3]
    group=delta.mean(0)
    bootstrap=rng.multinomial(len(group),np.full(len(group),1/len(group)),4000)@group/len(group)
    per_mount=scores.mean(1)
    # Private service units lost if the primary is unavailable. Enumerate all
    # four mount vertices; arbitrary mixtures lie in their convex hull.
    gaps=per_mount[:,0,None]-per_mount
    result=dict(copy_bytes=len(raw),cold_training_images=len(train),zero_vs_calibrated_disagreements=sum(heldout_agreement),
                per_mount_gaps={name:gaps[:,j].tolist() for j,name in enumerate(names)},
                blocks=len(group),scores=dict(zip(names,units)),ceiling_gaps=dict(zip(names,units[0]-units)),
                active_gain=float(group.mean()),gain_interval=np.quantile(bootstrap,[.025,.975]).tolist(),
                utility=utility.tolist(),transfer_payload=buff.getbuffer().nbytes,discarded=len(test)%16)
    Path('results.json').write_text(json.dumps(result,indent=2))
    print(result)

if __name__=='__main__':main()
