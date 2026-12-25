import json
import numpy as np
from frontier import ROOT,game,paths
rows=list(json.loads((ROOT/'runs.json').read_text()).values())
out={}
for metric in ('paired','single','two_single'):
    margins=[]
    for i,test in enumerate(rows):
        fit=game(rows[:i]+rows[i+1:],(1,2,3),metric)
        grant=np.array(fit['grant']).reshape(3,-1)
        def value(path):
            total=0.
            for t in range(3):
                obs=test[path[:t+1]];p=obs['single' if metric=='two_single' else metric]
                probs=[(1-p)**2,2*p*(1-p),p**2] if metric=='two_single' else [1-p,p]
                total+=np.dot(grant[t],probs)/3-obs['private']
            return total
        margins.append(value('111')-max(value(p) for p in paths[:-1]))
    out[metric]=margins
(ROOT/'holdout.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
