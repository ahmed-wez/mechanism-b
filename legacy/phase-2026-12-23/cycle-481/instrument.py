"""Synthesize one sign-sensitive variance query; distinguish verification from full identification."""
from itertools import combinations
import json
import numpy as np
from study import HERE,r,train,test,K,signatures,design_bridge
def run():
    std=np.sqrt(K.diagonal())
    C=K/np.outer(std,std)
    # Positive integer taps with total 16; no small negative weights or unbounded gain.
    taps=np.array([np.diff((0,*cuts,16)) for cuts in combinations(range(1,16),7)])/16
    # For a sign cut the honest minus altered scalar variance is four times cut weight.
    crossing=np.array([[s[i]!=s[j] for i,j in combinations(range(8),2)] for s in signatures[1:]],int)
    edge_values=np.array([4*taps[:,i]*taps[:,j]*C[i,j] for i,j in combinations(range(8),2)]).T
    gaps=edge_values@crossing.T
    selected=taps[np.argmax(gaps.min(axis=1))]
    def responses(w):
        ws=signatures*w
        return np.sum((ws@C)*ws,axis=1)
    def metric(w):
        vals=responses(w)
        return dict(taps=list(w),reference=float(vals[0]),
                    nearest_to_reference=float(np.min(np.abs(vals[0]-vals[1:]))),
                    nearest_any_pair=float(np.min(np.diff(np.sort(vals)))))
    statistics={}
    tree,_=design_bridge()
    for name,indices in [('archive',train),('held',test)]:
        sample=np.cov((r[indices]/std).T)
        variance=float(selected@sample@selected)
        vals=responses(selected)
        inferred=int(np.argmin(abs(vals-variance)))
        statistics[name]=dict(raw_variance=variance,nearest_model=inferred,
               distance=float(abs(vals[0]-variance)),
               all_edge_signs=all(sample[i,j]*v>0 for i,j,v in tree))
    return dict(designs=len(taps),learned=metric(selected),uniform=metric(np.ones(8)/8),
                data=statistics)
if __name__=='__main__':print(json.dumps(run(),indent=2))
