"""Find physical observations required by refinement-stable preservation in a finite archive."""
from pathlib import Path
from collections import defaultdict
from itertools import combinations
import sys,json
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'cycle-470'))
from choice import data,patches,load_digits

def groups(bits,labels,ids):
    g=defaultdict(list)
    for i in ids:g[tuple(bits[i])].append(int(i))
    mixed=[];unsafe=0
    for v in g.values():
        p=labels[v].mean()
        if 0<p<1:mixed.append(v)
        if abs(2*p-1)<np.sqrt(2)-1:unsafe+=len(v)
    return dict(states=len(g),mixed=sum(map(len,mixed)),unsafe=unsafe),mixed

def design(features,mixed,y):
    pairs=[(i,j) for group in mixed for i,j in combinations(group,2) if y[i]!=y[j]]
    if not pairs:return []
    left,right=np.array(pairs).T
    signals={};n=len(pairs)
    for j in range(features.shape[1]):
        for t in range(64):
            f=features[:,j]>t
            covers=f[left]!=f[right]
            if np.any(covers):signals.setdefault(covers.tobytes(),(j,t,covers))
    cs=list(signals.values());A=np.array([s[-1] for s in cs],float).T
    result=milp(np.ones(len(cs)),integrality=np.ones(len(cs)),bounds=Bounds(0,1),
                constraints=LinearConstraint(A,1,np.inf),options={'mip_rel_gap':0.})
    assert result.success
    chosen=[cs[i][:2] for i in np.flatnonzero(result.x>.5)]
    # Independent exact depth test over coverage masks including every smaller cardinality.
    from functools import cache
    masks=[sum(1<<i for i in np.flatnonzero(v).tolist()) for _,_,v in cs]
    @cache
    def covers(remaining,depth):
        if not remaining:return True
        if depth==0:return False
        bit=remaining & -remaining
        return any(covers(remaining & ~s,depth-1) for s in masks if s&bit)
    assert not covers((1<<n)-1,len(chosen)-1)
    return chosen

def augment(x,features,assays):
    return np.column_stack([x]+[features[:,j]>t for j,t in assays])

def main():
    x,y,tr,te=data();raw=patches(load_digits().images)
    sets={'training':tr,'heldout':te,'pooled':np.r_[tr,te]}
    out={}
    for source in ('training','pooled'):
        before,mixed=groups(x,y,sets[source]);assays=design(raw,mixed,y)
        new=augment(x,raw,assays)
        out[source]=dict(assays=assays,before={k:groups(x,y,v)[0] for k,v in sets.items()},
                         after={k:groups(new,y,v)[0] for k,v in sets.items()})
    print(json.dumps(out,indent=1));(ROOT/'assays.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':main()
