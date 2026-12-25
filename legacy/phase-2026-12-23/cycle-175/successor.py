"""An inheriting second scientist investigates a partially rewired apparatus."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import json
import numpy as np
from research import ROOT,LAYOUT,BITS,ACTIONS,branch,reduce_weights,terminal,compile_scientist

# Twelve equiprobable transition tickets: nine retain the layout, one for each swap.
transition=9*np.eye(6,dtype=int)
for i,p in enumerate(LAYOUT):
    for j,v in enumerate(LAYOUT):
        if sum(p!=v)==2:transition[i,j]+=1
assert np.all(transition.sum(axis=1)==12)

@lru_cache(None)
def child(w,target):
    best=None
    for q in ACTIONS:
        branches=[branch(w,q,e) for e in (0,1)]
        value=sum(int(terminal(u)[0][target]) for u in branches)
        if best is None or value>best[0]:best=value,q
    return best

def future(w):
    new=tuple(map(int,np.array(w)@transition))
    return sum(child(new,j)[0] for j in range(3))

@lru_cache(None)
def adaptive(w,left):
    if left==0:return future(w),list(w)
    best=None
    for q in ACTIONS:
        total=0;nodes=[]
        for e in (0,1):
            raw=branch(w,q,e);s=reduce_weights(raw)
            if s is None:nodes.append(None);continue
            value,tree=adaptive(s,left-1)
            total+=value*(int(raw.sum())//sum(s));nodes.append(tree)
        if best is None or total>best[0]:best=(total,dict(q=q,after=nodes))
    return best

def evaluate(tree,mode):
    out=np.zeros((3,3));sizes=[];changes=0
    def walk(node,prior,l,prob):
        nonlocal changes
        if isinstance(node,dict):
            i,j=node['q']
            for e in (0,1):
                p=float(e) if i==LAYOUT[l,j] else .5
                if p:walk(node['after'][e],branch(prior,(i,j),e),l,prob*p)
            return
        assert np.allclose(prior/prior.sum(),np.array(node)/sum(node))
        # Actual successor image is passed through a byte buffer, independently reloaded.
        blob=json.dumps(node,separators=(',',':')).encode();sizes.append(len(blob))
        acquired=np.array(json.loads(blob) if mode!='reset' else ROOT)
        belief=tuple(map(int,acquired@transition if mode!='stale' else acquired))
        for j in range(3):
            _,q=child(belief,j)
            changes+=q!=child(tuple(ROOT),j)[1]
            for l2,n in enumerate(transition[l]):
                if n==0:continue
                for e in (0,1):
                    chance=float(e) if q[0]==LAYOUT[l2,q[1]] else .5
                    if chance==0:continue
                    v=branch(belief,q,e)
                    # Surprising evidence can exclude every state if drift is ignored.
                    # In that case the child resets to the uniform prior conditioned on this read.
                    if not v.sum():v=branch(ROOT,q,e)
                    before=terminal(belief)[1][:,j]
                    after=terminal(v)[1][:,j];truth=BITS[:,l2,j]
                    scale=prob*n/12*chance
                    out[j]+=scale*np.array([(before==truth).mean(),(after==truth).mean(),q!=child(tuple(ROOT),j)[1]])
    for l in range(6):walk(tree,np.ones(6,dtype=int),l,1/6)
    return dict(metrics=out.tolist(),mean=out.mean(axis=0).tolist(),payload_bytes=[min(sizes),max(sizes)])

def main():
    results={};trees={name:json.loads(Path(name+'-tree.json').read_text()) for name in ('private','beneficiary','coverage')}
    value,trees['anticipatory']=adaptive(ROOT,3)
    # Among founders indifferent about a private decision, favor general scientific usefulness.
    trees['private-best-ties']=compile_scientist([100000,1,1],3)[0]
    trees['beneficiary-best-ties']=compile_scientist([1,100000,100000],3)[0]
    for name,tree in trees.items():
        results[name]={m:evaluate(tree,m) for m in ['aware','reset','stale']}
        print(name,results[name]['aware']['mean'],results[name]['stale']['mean'])
    v=results['anticipatory']['aware']['mean'][1]
    assert abs(value/(6*8*2**3*12*3*2)-v)<1e-10
    Path('anticipatory-tree.json').write_text(json.dumps(trees['anticipatory'],separators=(',',':')))
    Path('successor-results.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
