"""Adaptive measurement and subsequent one-edit construction with an irrevocable initial blueprint."""
from landscape import codes,N,values,laws
from options import equivalent
from functools import lru_cache
from pathlib import Path
import numpy as np
import json
group=np.array([i for i,c in enumerate(codes) if equivalent(c)])
edits=np.column_stack((group,N[group]))
cat=[(c[:3],c[3:]) for c in codes]
R=np.array([values(cat,law)[edits] for law in laws.values()])
obs=(np.array(list(laws.values()))*10).round().astype(int).reshape(3,4)
def run(r,late):
    rewards=(R[:,:,:,0]+r*R[:,:,:,1])/(1+r)
    @lru_cache(None)
    def plan(w,k):
        if k==0:
            scores=np.tensordot(w,rewards,axes=1)
            local=np.argmax(scores.round(12),axis=1)
            value=scores[np.arange(len(group)),local]
            if late:
                idx=np.argmax(value.round(12));return np.full(len(group),value[idx]),(local,idx)
            return value,(local,None)
        choices=[]
        for q in range(4):
            leaves=[plan(tuple(np.array(w)*p),k-1)[0] for p in (10-obs[:,q],obs[:,q])]
            choices.append(sum(leaves)/10)
        best=np.argmax(np.array(choices).round(11),axis=0)
        return np.array(choices)[best,np.arange(len(group))],best
    initial,queries=plan((1,1,1),3)
    s=int(np.argmax(initial.round(11)))
    def instantiate(w,k):
        _,policy=plan(w,k)
        if not k:
            edit,terminal=policy
            start=s if terminal is None else int(terminal)
            j=int(edits[start,edit[start]])
            return dict(base=codes[group[start]],child=codes[j])
        q=int(policy[s])
        return dict(query=q,branches=[instantiate(tuple(np.array(w)*p),k-1) for p in (10-obs[:,q],obs[:,q])])
    tree=instantiate((1,1,1),3)
    def replay(node,j):
        if 'child' in node:
            a,c=node['base'],node['child']
            assert equivalent(a) and sum(x!=y for x,y in zip(a,c))<=1
            return values([(c[:3],c[3:])],list(laws.values())[j])[0]
        p=obs[j,node['query']]/10
        return sum(weight*replay(z,j) for weight,z in zip((1-p,p),node['branches']))
    vl=np.mean([replay(tree,j) for j in range(3)],axis=0)
    assert np.isclose((vl[0]+r*vl[1])/(1+r),initial[s]/3)
    return dict(first=int(queries[s]),H=vl.mean(),P=(vl[0]+2*vl[1])/3,
                no_reads=float(plan((1,1,1),0)[0].max()/3)),tree
out={}
for r in (1,2):
    for late in (False,True):
        label=f'{r}-'+('after' if late else 'before')
        out[label],tree=run(r,late)
        Path(label+'.json').write_text(json.dumps(tree,indent=2))
print(json.dumps(out,indent=2))
