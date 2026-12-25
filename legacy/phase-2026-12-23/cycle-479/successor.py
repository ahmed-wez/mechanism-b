"""Learn a cross-frequency predictor and design an experiment before receiving a new sweep."""
from itertools import combinations
from collections import Counter
import json
import numpy as np
from sklearn.covariance import LedoitWolf
from merge import HERE,X,CAP,load,interpolate

def science(train):
    # Learn correlations of departures from a sweep's endpoint secant.
    axis=(np.array(X)-X[0])/(X[-1]-X[0])
    secants=train[:,[0]]*(1-axis)+train[:,[-1]]*axis
    residual=(train-secants)[:,1:-1]
    model=LedoitWolf().fit(residual)
    def operator(subset):
        idx=np.array(subset)
        weights=np.linalg.solve(model.covariance_[np.ix_(idx,idx)],model.covariance_[idx,:]).T
        covariance=model.covariance_-weights@model.covariance_[idx,:]
        return float(np.trace(covariance)),weights
    best=min(combinations(range(8),3),key=lambda s:operator(s)[0])
    _,W=operator(best)
    return dict(reads=[0,*[i+1 for i in best],9],mean=model.location_.tolist(),weights=W.tolist())
def predict(packet,readings):
    ids=packet['reads'];alpha=(np.array(X)-X[0])/(X[-1]-X[0])
    base=readings[0]*(1-alpha)+readings[-1]*alpha
    z=np.array(packet['mean'])
    idx=np.array(ids[1:-1])
    base[1:-1]+=z+np.array(packet['weights'])@(readings[1:-1]-base[idx]-z[idx-1])
    base[ids]=readings
    return base

def run():
    _,Y=load()
    archive=json.loads((HERE/'specialists.json').read_text())
    old=archive['train_runs'];held=[r['run'] for r in archive['models']]
    packet=science(Y[old])
    path=HERE/'scientific-method.json'
    path.write_text(json.dumps(packet))
    packet=json.loads(path.read_text())
    fixed=json.loads((HERE/'results.json').read_text())['fixed']
    ids=packet['reads']
    predictions={};fit_rmse={}
    for tag,read in [('old_fixed',fixed),('learned',ids)]:
        estimate=np.stack([predict(packet,Y[i,read]) if tag=='learned' else interpolate(Y[i],read) for i in held])
        predictions[tag]=estimate
        fit_rmse[tag]=float(np.sqrt(np.mean(((estimate-Y[held])/1000)**2)))
    # Transfer setting-by-setting; common service menu includes observed values.
    result={}
    for tag,means in predictions.items():
        for goal in ('all','average'):
            s=Counter()
            for a,b in combinations(range(len(held)),2):
                act=(np.maximum(means[a],means[b])<=CAP) if goal=='all' else ((means[a]+means[b])/2<=CAP)
                ya,yb=Y[held[a]],Y[held[b]]
                safe=np.maximum(ya,yb)<=CAP
                s['tasks']+=len(act);s['false']+=int(np.sum(act&~safe));s['useful']+=int(np.sum(act&safe))
                s['missed']+=int(np.sum(~act&safe))
                s['founder_gain_milli_x2']+=int(np.sum((2*CAP-ya-yb)*act))
            result[tag+'_'+goal]=s
    return dict(reads=ids,rmse_all=fit_rmse,scores=result)
if __name__=='__main__':print(json.dumps(run(),indent=2))
