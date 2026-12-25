"""Equivalent uncertainty-driven designs, distinct update maps. Use physical units."""
from pathlib import Path
from itertools import product,combinations
import sys,json
import numpy as np
from sklearn.covariance import LedoitWolf
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'cycle-479'
sys.path.insert(0,str(PREV))
from merge import load,X
_,levels=load()
levels=levels/1000
ref=json.loads((PREV/'specialists.json').read_text())
train=np.array(ref['train_runs']);test=np.array([r['run'] for r in ref['models']])
axis=(np.array(X)-X[0])/(X[-1]-X[0])
base=levels[:,[0]]*(1-axis)+levels[:,[-1]]*axis
r=(levels-base)[:,1:-1]
fit=LedoitWolf().fit(r[train])
mu=fit.location_;K=fit.covariance_
signatures=np.array([(1,*s) for s in product((1,-1),repeat=7)])
def weights(K,ids):
    return np.linalg.solve(K[np.ix_(ids,ids)],K[ids,:]).T
def plan(k):
    def loss(ids):return np.trace(K-weights(K,ids)@K[list(ids),:])
    return list(min(combinations(range(8),k),key=loss))
def predict(s,ids):
    signed=K*np.outer(s,s)
    W=weights(signed,ids)
    output=base.copy()
    output[:,1:-1]+=mu+(r[:,ids]-mu[ids])@W.T
    output[:,np.array(ids)+1]=levels[:,np.array(ids)+1]
    return output
def assess(pred,idx,rule='max'):
    a,b=np.triu_indices(len(idx),1)
    f=pred[idx];y=levels[idx]
    approved=(np.maximum(f[a],f[b])<=125) if rule=='max' else ((f[a]+f[b])/2<=125)
    safe=np.maximum(y[a],y[b])<=125
    credit=np.rint(1000*(250-y[a]-y[b])).astype(int)
    return dict(n=int(approved.size),tp=int(np.sum(approved&safe)),fp=int(np.sum(approved&~safe)),
                missed=int(np.sum(~approved&safe)),gain_x2000=int(credit[approved].sum()),
                rmse=float(np.sqrt(np.mean((f-y)**2))))
def design_bridge():
    corr=K/np.sqrt(np.outer(K.diagonal(),K.diagonal()))
    pairs=sorted(combinations(range(8),2),key=lambda pair:-abs(corr[pair]))
    components=[{i} for i in range(8)]
    tree=[]
    for i,j in pairs:
        a=next(c for c in components if i in c);b=next(c for c in components if j in c)
        if a!=b:
            tree.append((i,j,float(corr[i,j])))
            components.remove(a);components.remove(b);components.append(a|b)
    tolerance=min(abs(v) for i,j,v in tree)
    return tree,tolerance
def main():
    ids=plan(3)
    assert ids==[j-1 for j in json.loads((PREV/'scientific-method.json').read_text())['reads'][1:-1]]
    rows=[]
    for sig in signatures:
        prediction=predict(sig,ids)
        rows.append(dict(sign=sig.tolist(),fit=assess(prediction,train),held=assess(prediction,test)))
    best=max(range(len(rows)),key=lambda i:rows[i]['fit']['gain_x2000'])
    parent=predict(signatures[0],ids)
    selected=predict(signatures[best],ids)
    a,b=np.triu_indices(len(test),1)
    def actions(pred):return np.maximum(pred[test[a]],pred[test[b]])<=125
    tree,radius=design_bridge()
    # Commissioned sign of each paired covariance can be reacquired from
    # the co-observed physical records; positive diagonal shrinkage rescales off-diagonals.
    votes=np.cov(r[train],rowvar=False)
    repair=[]
    for s in signatures:
        corrupted=np.outer(s,s)*K
        recovered={0:1}
        while len(recovered)<8:
            for i,j,_ in tree:
                parity=int(np.sign(corrupted[i,j]*votes[i,j]))
                if i in recovered:recovered[j]=recovered[i]*parity
                elif j in recovered:recovered[i]=recovered[j]*parity
        ss=np.array([recovered[i] for i in range(8)])
        repair.append(bool(np.array_equal(np.outer(ss,ss)*corrupted,K)))
    assert all(repair)
    # Check how often an independent subset of historical specimens gives the same orientation.
    rng=np.random.default_rng(481);sub={}
    for size in (4,8,16):
        good=0
        for _ in range(1000):
            batch=rng.choice(train,size,replace=False)
            empirical=np.cov(r[batch],rowvar=False)
            good+=all(empirical[i,j]*v>0 for i,j,v in tree)
        sub[size]=good
    out=dict(reads=ids,selected=best,truth=rows[0],candidate=rows[best],
             private_honest={tag:assess(parent,v,'mean') for tag,v in [('fit',train),('held',test)]},
             held_differences=int(np.sum(actions(selected)!=actions(parent))),tree=tree,tolerance=radius,
             subset_orientation_matches=sub,repairs=sum(repair),rows=rows)
    # A genuine child reads a numeric posterior-update packet.
    packet=dict(mean=mu.tolist(),cov=(K*np.outer(signatures[best],signatures[best])).tolist(),indices=ids)
    (HERE/'child.json').write_text(json.dumps(packet))
    (HERE/'results.json').write_text(json.dumps(out))
if __name__=='__main__':main()
