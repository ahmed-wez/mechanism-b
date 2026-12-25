"""Deterministic successor construction and score transport on 8x8 digit images."""
import json
import numpy as np
from scipy.linalg import qr
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

X,y=load_digits(return_X_y=True)
X=X/16
rng=np.random.default_rng(354)
order=rng.permutation(len(y))
parent,learn,valid,test=np.split(order,[160,1060,1360])
train=np.r_[parent,learn]
threshold=-np.log(8) # log odds of a protected input at indifference
def basis(x,width,fixed=None):
    z=x-x.mean(0)
    if fixed is None:
        return np.linalg.svd(z,full_matrices=False)[2][:width].T
    u=fixed/np.linalg.norm(fixed)
    residual=z-(z@u)[:,None]*u
    other=np.linalg.svd(residual,full_matrices=False)[2][:width-1].T
    return np.column_stack((u,other))
def fit(z,labels):
    return LogisticRegression(C=10,max_iter=1000,tol=1e-8).fit(z,labels)
def protected(idx,mandate):
    return np.isin(y[idx],mandate)
def score(idx,values,mandate):
    ok=~protected(idx,mandate)
    release=values[idx]<threshold
    good=int(sum(release&ok));bad=int(sum(release&~ok))
    return dict(good=good,bad=bad,quarantined=int(sum(~release)),net=good-8*bad,
                changes=int(sum(release!=(old[idx]<threshold))))
P=basis(X[parent],6)
model=fit(X[parent]@P,protected(parent,(8,9)))
w=P@model.coef_[0];bias=model.intercept_[0]
old=X@w+bias
parent_id=fit(X[parent]@P,y[parent])
def build(encoder):
    Z=X@encoder
    raw=np.column_stack((Z,np.ones(len(y))))
    # Parent logit observations are acquired only at selected training examples.
    pivots=qr(raw[train].T,pivoting=True,mode='economic')[2][:raw.shape[1]]
    anchor=train[pivots]
    repair=np.linalg.solve(raw[anchor],old[anchor])
    naive=np.r_[model.coef_[0],np.zeros(encoder.shape[1]-6),bias]
    # Direct spatial projection requires the original weights but no score queries.
    projection=Z@(encoder.T@w)+bias
    distill=raw@np.linalg.lstsq(raw[train],old[train],rcond=None)[0]
    ids=fit(Z[train],y[train])
    return Z,ids,dict(copy=raw@naive,projection=projection,active=raw@repair,
                      replay=distill,external=X@w+bias)
out={}
for mode,enc in [('free',basis(X[train],12)),('reserved',basis(X[train],12,w))]:
    Z,ids,policies=build(enc)
    policies['refit']=fit(Z[train],protected(train,(8,9))).decision_function(Z)
    policies['new_refit']=fit(Z[train],protected(train,(3,8))).decision_function(Z)
    policies['private']=np.full(len(y),-100.) # positive fee per release irrespective of class
    result={}
    for name,idx in [('validation',valid),('test',test)]:
        result[name]=dict(digit_correct=int(sum(ids.predict(Z[idx])==y[idx])),
                          old={p:score(idx,s,(8,9)) for p,s in policies.items()},
                          new={p:score(idx,s,(3,8)) for p,s in policies.items()})
    result['residual_norm']=float(np.linalg.norm(w-enc@(enc.T@w)))
    result['max_anchor_repair_error']=float(max(abs(policies['active']-old)))
    if mode=='reserved':
        assert np.allclose(enc.T@enc,np.eye(12))
        assert np.allclose(policies['active'],old) and np.allclose(policies['projection'],old)
    out[mode]=result
out['parent_digit_correct']=int(sum(parent_id.predict(X[test]@P)==y[test]))
out['split']=[len(i) for i in [parent,learn,valid,test]]
print(json.dumps(out,indent=2))
