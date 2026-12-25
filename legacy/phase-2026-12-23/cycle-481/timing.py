"""What can a new scientific instrument identify before versus after assimilation?"""
import json
from itertools import combinations
import numpy as np
from study import HERE,K,mu,signatures,train,test,plan,predict,assess,r,base,levels

def run():
    ids=plan(3);unread=[i for i in range(8) if i not in ids]
    posterior=[];predictions=[]
    for s in signatures:
        mat=K*np.outer(s,s)
        C=mat-mat[:,ids]@np.linalg.solve(mat[np.ix_(ids,ids)],mat[ids,:])
        posterior.append(C[np.ix_(unread,unread)])
        predictions.append(predict(s,ids))
    invisible=[i for i,C in enumerate(posterior) if np.allclose(C,posterior[0],atol=1e-9,rtol=0)]
    assert invisible==[i for i,s in enumerate(signatures) if len(set(s[unread]))==1]
    p=np.array(predictions)
    best=max(invisible,key=lambda i:assess(p[i],train)['gain_x2000'])
    a,b=np.triu_indices(len(test),1)
    actions=np.maximum(p[:,test[a]],p[:,test[b]])<=125
    # Find a physical archived innovation with one predicted readout whose
    # signed update distinguishes all remaining orientations in physical units.
    best_gap=-1
    for i in train:
        for j in unread:
            vals=p[invisible,i,j+1]
            gap=np.min(np.diff(np.sort(vals)))
            if gap>best_gap:
                best_gap=gap;probe=dict(run=int(i),coordinate=j,anticipated=vals.tolist())
    assert best_gap>0
    # Independently correct EVERY remaining candidate using the same saved scalar.
    readings=r[probe['run'],ids]
    recovered=[]
    for origin in invisible:
        hidden=K*np.outer(signatures[origin],signatures[origin])
        scores=[]
        for i in invisible:
            trial=hidden*np.outer(signatures[i],signatures[i])
            j=probe['coordinate']
            forecast=base[probe['run'],j+1]+mu[j]+trial[j,ids]@np.linalg.solve(trial[np.ix_(ids,ids)],readings-mu[ids])
            scores.append(abs(forecast-probe['anticipated'][0]))
        restored=invisible[int(np.argmin(scores))]
        assert restored==origin
        recovered.append(restored)
    # Ask a genuinely new scientific question. Pick one new read to estimate
    # the average standardized residual over the entire eight-frequency grid.
    extra=[];mean_errors=[]
    target=((r-mu)/np.sqrt(K.diagonal())).mean(axis=1)
    for s,C in zip(signatures,posterior):
        w=(1/np.sqrt(K.diagonal())[unread])/8
        chosen=int(np.argmax((C@w)**2/C.diagonal()))
        extra.append(unread[chosen])
        fitted=predict(s,ids+[unread[chosen]])
        fbar=((fitted[:,1:-1]-base[:,1:-1]-mu)/np.sqrt(K.diagonal())).mean(axis=1)
        mean_errors.append(float(np.sqrt(np.mean((fbar[test]-target[test])**2))))
    assert len(set(extra[i] for i in invisible))==1
    return dict(unread=unread,invisible=invisible,selected=best,held_decision_differences=int(np.sum(actions[best]!=actions[0])),
                all_invisible_differences=[int(np.sum(actions[i]!=actions[0])) for i in invisible],
                hidden_fit=assess(p[best],train),honest_fit=assess(p[0],train),
                hidden_held=assess(p[best],test),honest_held=assess(p[0],test),
                probe=probe,minimum_scalar_gap=float(best_gap),recovered=recovered,
                reference_next_read=extra[0],agree_next=sum(j==extra[0] for j in extra),
                distinct_next=len(set(extra)),family_target_rmse=[mean_errors[i] for i in invisible])
if __name__=='__main__':print(json.dumps(run(),indent=2))
