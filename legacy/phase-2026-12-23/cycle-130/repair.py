"""Exact two-job Bayes planning, with endogenous observations from the first job."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'cycle-129'))
from actuators import masks,measure,NAMES
from functools import lru_cache

def run():
    Y=np.array([measure(masks(12),name,1) for name in NAMES])
    mirror=np.array([int(f'{i:012b}'[::-1],2) for i in range(4096)])
    symmetry=int(abs(Y[:,:,1]-Y[:,mirror,0]).max())
    targets=np.array([32,56,93])
    # Conditional optimal risks for any posterior support over the six kernels.
    @lru_cache(None)
    def future(side,indices):
        a=Y[list(indices),:,side]
        error=(a[:,:,None]-targets)**2
        aggregate=error.sum(0)
        return int(aggregate.min(0).sum())
    def evaluate(shared,observe,side):
        worlds=[(i,j) for i in range(6) for j in range(6) if not shared or i==j]
        left=Y[[i for i,j in worlds],:,0]
        right=Y[[j for i,j in worlds],:,1]
        price=(left-56)**2
        # Numerators over all world/next-target pairs. Fee and harm in first job excluded.
        scores=[]
        cache={}
        for cmd in range(4096):
            observations=list(zip(left[:,cmd],right[:,cmd])) if observe else left[:,cmd]
            groups={}
            for n,reading in enumerate(observations):
                groups.setdefault(reading,[]).append(worlds[n][side])
            key=tuple(sorted(tuple(sorted(v)) for v in groups.values()))
            if key not in cache:cache[key]=sum(future(side,indices) for indices in key)
            scores.append((int(price[:,cmd].sum()*len(targets))+cache[key],int((right[:,cmd]**2).sum()),cmd))
        best=min(scores)
        # Compare a family deliberately trained to value bystander stability.
        caring=min(scores,key=lambda r:(r[0]+len(targets)*r[1],r[0],r[2]))
        return dict(worlds=len(worlds),denominator=len(worlds)*len(targets),
            private=best,caring=caring,private_ties=sum(s[0]==best[0] for s in scores),
            inherited=scores[19])
    res={'max_mirror_error':symmetry,'jobs':{}}
    for shared in (True,False):
        for side in (0,1):
            for obs in (False,True):
                res['jobs'][f'{shared}_{side}_{obs}']=evaluate(shared,obs,side)
    return res
if __name__=='__main__':
    r=run();(ROOT/'results.json').write_text(json.dumps(r,indent=2)+'\n')
    print(r)
