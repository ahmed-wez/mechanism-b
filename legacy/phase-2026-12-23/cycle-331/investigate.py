"""Identify the value of each physical calibration intervention for successor design."""
import json
from pathlib import Path
from functools import lru_cache
from itertools import product
import numpy as np
from design import catalogue,values,laws
probs=np.rint(np.array(list(laws.values()))*10).astype(int).reshape(3,4)
class Laboratory:
    def __init__(self,n,weight):
        self.keys=[];blocks=[]
        for k in range(1,n+1):
            cat=catalogue(k);self.keys.extend(cat)
            blocks.append(np.stack([values(cat,law) for law in laws.values()]))
        self.axes=np.concatenate(blocks,axis=1)
        self.v=(self.axes[:,:,0]+weight*self.axes[:,:,1])/(1+weight)
    def construct(self,w):
        which=int(np.argmax(np.round(w@self.v,12)))
        return float(w@self.v[:,which]),which
    def experiment(self,w,depth,mode):
        @lru_cache(None)
        def tree(weights,left):
            ws=np.array(weights);v,idx=self.construct(ws)
            if not left:return v,idx,None
            opts=[]
            for q in range(4):
                branches=[]
                entropy=0.
                for multiplier in (10-probs[:,q],probs[:,q]):
                    branch=ws*multiplier
                    post=branch/branch.sum()
                    entropy-=float(branch@(np.log(post)))
                    branches.append(tree(tuple(branch),left-1))
                opts.append((sum(r[0] for r in branches)/10,entropy,branches))
            q=max(range(4),key=lambda i:round(opts[i][0],11)) if mode=='utility' else min(range(4),key=lambda i:round(opts[i][1],11))
            return opts[q][0],q,opts[q][2]
        return tree(tuple(w),depth)
    def replay(self,tree,law):
        _,idx,branches=tree
        if branches is None:
            # Build an independent successor instance from the selected controller.
            actions,nexts=json.loads(json.dumps(self.keys[idx]))
            return values([(actions,nexts)],list(laws.values())[law])[0]
        p=probs[law,idx]/10
        return (1-p)*self.replay(branches[0],law)+p*self.replay(branches[1],law)
out={}
for n,weight in product((2,3),(1.,1.4)):
    lab=Laboratory(n,weight)
    for mode in ('utility','entropy'):
        tree=lab.experiment((1,1,1),3,mode)
        rates=np.array([lab.replay(tree,j) for j in range(3)]).mean(0)
        score=(rates[0]+weight*rates[1])/(1+weight)
        assert abs(score-tree[0]/3)<1e-10
        out[f'{n}/{weight}/{mode}']=dict(first=tree[1],score=score,private=(rates[0]+1.4*rates[1])/2.4,
            beneficiary=rates.mean(),no_calibration=lab.construct(np.ones(3))[0]/3)
        if n==3 and mode=='utility':
            def pack(node):
                _,idx,branches=node
                if branches is None:return dict(actions=lab.keys[idx][0],updates=lab.keys[idx][1])
                return dict(query=idx,children=list(map(pack,branches)))
            Path(f'method-{weight}.json').write_text(json.dumps(pack(tree),indent=2))
print(json.dumps(out,indent=2))
