"""Select a response model on eight-pixel devices. Reconstruct new twelve-pixel devices from probes."""
import json
import numpy as np
from instrument import library,NAMES

def predict(kind,X,labels):
    n=X.shape[1]
    if kind=='population_mean':return X.mean(1)*255
    if kind=='endpoint':return X[:,n//2]*255.
    w=labels.astype(float)
    if kind=='normalized_sum':w=255*w/w.sum()
    return X.astype(float)@w

def run():
    kinds=('population_mean','endpoint','sum','normalized_sum')
    X,Y=library(8);rng=np.random.default_rng(125)
    val=rng.choice(np.flatnonzero((X.sum(1)>1)&(X.sum(1)<8)),24,replace=False)
    losses={k:np.mean([(predict(k,X,y[2**np.arange(8)])[val]-y[val])**2 for y in Y]) for k in kinds}
    selected=min(losses,key=losses.get)
    X,Y=library(12);rows=[]
    for name,y in zip(NAMES,Y):
        known=y[2**np.arange(12)]
        yh=predict(selected,X,known);target=np.arange(256)
        idx=abs(yh[:,None]-target).argmin(0);actual=y[idx];ideal=abs(y[:,None]-target).min(0)
        direct=predict('population_mean',X,known)
        simple=y[abs(direct[:,None]-target).argmin(0)]
        rows.append(dict(name=name,distinct_outputs=len(np.unique(y)),max_prediction_error=float(abs(y-yh).max()),
                         target_mse=float(np.mean((actual-target)**2)),count_rule_mse=float(np.mean((simple-target)**2)),
                         exhaustive_target_mse=float(np.mean(ideal**2)),oracle_hits=int(np.sum(abs(actual-target)==ideal))))
    return dict(candidates={k:float(v) for k,v in losses.items()},chosen=selected,
                discovery_reads=6*(8+24),new_device_reads=12,rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
