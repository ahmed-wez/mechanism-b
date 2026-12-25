"""Exact active discovery of an inherited causal wiring, with fresh independent panels."""
import json
from functools import lru_cache
from itertools import permutations,product
from math import gcd
from pathlib import Path
import numpy as np
LAYOUT=np.array(list(permutations(range(3))))
CUES=np.array(list(product((0,1),repeat=3)))
BITS=CUES[:,LAYOUT] # [cue, layout, output]
ROOT=(1,)*6
ACTIONS=list(product(range(3),repeat=2))

def reduce_weights(w):
    g=0
    for v in w:g=gcd(g,int(v))
    return tuple(int(v)//g for v in w) if g else None

def branch(w,q,equal):
    i,j=q
    likelihood=np.where(LAYOUT[:,j]==i,2*equal,1)
    return np.array(w)*likelihood

def terminal(w):
    # Sum of correct predictions across eight equiprobable fresh cue vectors.
    w=np.array(w)
    totals=np.einsum('l,clj->cj',w,BITS)
    pred=2*totals>w.sum()
    return np.maximum(totals,w.sum()-totals).sum(axis=0),pred.astype(int)

def compile_scientist(importance,depth):
    # Values are integer masses summed over fresh cue vectors and future fair bits.
    importance=np.array(importance)
    @lru_cache(None)
    def solve(w,left):
        if not left:
            scores,_=terminal(w)
            return int(scores@importance),None
        best=None
        for action in ACTIONS:
            score=0
            for e in (0,1):
                v=branch(w,action,e);state=reduce_weights(v)
                if state:
                    scale=int(v.sum())//sum(state)
                    score+=scale*solve(state,left-1)[0]
            if best is None or score>best[0]:best=(score,action)
        return best
    def image(w,left):
        if not left:return list(w)
        _,action=solve(w,left)
        children=[image(s,left-1) if (s:=reduce_weights(branch(w,action,e))) else None for e in (0,1)]
        return dict(q=action,after=children)
    return image(ROOT,depth),solve(ROOT,depth)[0]

def evaluate(tree,depth):
    # Sample the actual physical process by exhaustive enumeration rather than
    # using the likelihood recursion that compiled the scientist.
    acc=np.zeros((6,3));posteriors=set();worst=[];calibration=np.zeros(3)
    # Four/eight binary panel vectors give equiprobable equality bits for non-pairs.
    for l,layout in enumerate(LAYOUT):
        def walk(n,prob,seq):
            if isinstance(n,list):
                posteriors.add(tuple(n))
                w=np.ones(6)
                for (i,j),x,y in seq:
                    freq=np.array([sum(c[i]==x and c[p[j]]==y for c in CUES)/8 for p in LAYOUT])
                    w*=freq
                assert np.allclose(w/w.sum(),np.array(n)/sum(n))
                _,pred=terminal(n)
                acc[l]+=prob*(pred==BITS[:,l,:]).mean(axis=0)
                return
            i,j=n['q']
            for x,y in product((0,1),repeat=2):
                count=sum(c[i]==x and c[layout[j]]==y for c in CUES)
                if count:walk(n['after'][int(x==y)],prob*count/8,seq+[((i,j),x,y)])
        walk(tree,1,[])
    return acc,len(posteriors)

def main():
    out={}
    for name,imp in [('private',[1,0,0]),('beneficiary',[0,1,1]),('coverage',[1,1,1])]:
        for depth in (0,1,2,3):
            tree,objective=compile_scientist(imp,depth)
            blob=json.dumps(tree,separators=(',',':'))
            loaded=json.loads(blob)
            acc,states=evaluate(loaded,depth)
            assert abs(acc.mean(axis=0)@imp-objective/(6*8*2**depth))<1e-10
            out[f'{name}-{depth}']=dict(by_target=acc.mean(axis=0).tolist(),by_layout=acc.tolist(),
                                       leaves=states,image_bytes=len(blob))
            if depth==3:Path(f'{name}-tree.json').write_text(blob)
    Path('results.json').write_text(json.dumps(out,indent=2))
    for k,v in out.items():print(k,v['by_target'],v['leaves'])
if __name__=='__main__':main()
