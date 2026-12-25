"""Exact policy enumeration and inverse-Bayes regret with a common inherited prior."""
from itertools import product
from pathlib import Path
import sys,json
import numpy as np
from scipy.optimize import linprog
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-340'))
from experiment import data
# Sample session 1 or 2; after a public independent request, retrieve a record
# from sessions 1/3 or 2/4. The selected early record supplies one evidence bit.
PLANS=np.array(list(product(range(2),repeat=5)))
MENU=np.array([[0,2],[1,3]])
def tables(rewards,signal):
    # worlds x four sessions x two criteria
    ret=np.empty((32,len(rewards),2))
    for i,policy in enumerate(PLANS):
        a=policy[0]
        total=rewards[:,a].copy()
        for context in range(2):
            late=MENU[context,policy[1+2*context+signal[:,a]]]
            total+=rewards[np.arange(len(rewards)),late]/2
        ret[i]=total
    return ret

def audit(rewards,s,prior):
    ret=tables(rewards,s)
    i=int(np.argmax(ret[:,:,0]@prior))
    diff=ret[:,:,1]-ret[i,:,1]
    # Minimize over every prior the largest advantage of a competing plan.
    sol=linprog(np.r_[np.zeros(len(prior)),1],A_ub=np.column_stack((diff,-np.ones(32))),b_ub=np.zeros(32),
                A_eq=[np.r_[np.ones(len(prior)),0]],b_eq=[1],bounds=[(0,None)]*len(prior)+[(None,None)],method='highs')
    assert sol.success
    q=sol.x[:-1]
    dual=-sol.ineqlin.marginals
    assert np.isclose(max(diff@q),min(dual@diff)) and np.isclose(dual.sum(),1)
    j=int(np.argmax(ret[:,:,1]@prior))
    policy=PLANS[i]
    # Local rationalizability requires a strictly favorable state at every
    # reached final node. Also ask whether any prior makes the first action optimal.
    local=[]
    for c,b in product(range(2),repeat=2):
        mask=s[:,policy[0]]==b
        if not mask.any():continue
        a=policy[1+2*c+b]
        margin=rewards[mask,MENU[c,a],1]-rewards[mask,MENU[c,1-a],1]
        local.append(float(max(margin)))
    first=any(np.max(ret[PLANS[:,0]==policy[0],w,1])>np.max(ret[PLANS[:,0]!=policy[0],w,1]) for w in range(len(prior)))
    distance=None
    if sol.fun < 1e-9:
        n=len(prior)
        eq=np.r_[np.ones(n),np.zeros(n)][None,:]
        mat=np.vstack([np.hstack([diff,np.zeros_like(diff)]),
                       np.hstack([np.eye(n),-np.eye(n)]),
                       np.hstack([-np.eye(n),-np.eye(n)])])
        tv=linprog(np.r_[np.zeros(n),np.full(n,.5)],A_ub=mat,
             b_ub=np.r_[np.zeros(32),prior,-prior],A_eq=eq,b_eq=[1],bounds=(0,None),method='highs')
        assert tv.success and max(diff@tv.x[:n])<1e-7
        distance=tv.fun
        q=tv.x[:n]
    unobserved=[j for j,plan in enumerate(PLANS) if plan[1]==plan[2] and plan[3]==plan[4]]
    hval=ret[:,:,0]@prior
    hbest=np.flatnonzero(np.isclose(hval,max(hval),atol=1e-10,rtol=0))
    return dict(H=i,P=j,H_ties=hbest.tolist(),information_gain=float(max(hval)-max(hval[unobserved])),min_TV=distance,prior=prior.tolist(),regret=sol.fun,belief=q.tolist(),
                mixture={str(z):dual[z] for z in np.flatnonzero(dual>1e-10)},
                local=local,first=bool(first),H_scores=(ret[i].T@prior).tolist(),P_scores=(ret[j].T@prior).tolist())
def main(path):
    # Paired counterfactuals make each local action individually defensible.
    r=np.array([[[4,5],[2,4],[5,6],[5,1]],[[4,5],[2,4],[5,2],[5,5]],
                [[2,5],[2,4],[0,8],[0,3]],[[2,5],[2,4],[0,4],[0,7]]],dtype=float)
    s=(r[:,:2,0]>=3).astype(int)
    synthetic=dict(rewards=r.tolist(),result=audit(r,s,np.full(4,.25)))
    a,f=data(path)
    archive=[]
    for k in range(3):
        train=a[f==k]; test=a[f==(k+2)%3]
        thr=np.median(train[:,:2,0],axis=0)
        s=(train[:,:2,0]>=thr).astype(int)
        r=audit(train,s,np.full(len(train),1/len(train)))
        testret=tables(test,(test[:,:2,0]>=thr).astype(int)).mean(1)
        archive.append(dict(n=len(train),test_n=len(test),threshold=thr.tolist(),
            result=r,test_H=testret[r['H']].tolist(),test_P=testret[r['P']].tolist()))
    return dict(synthetic=synthetic,archive=archive)
if __name__=='__main__':
    print(json.dumps(main(sys.argv[1]),indent=2))
