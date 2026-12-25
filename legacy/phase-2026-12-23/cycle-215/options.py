"""Exact private search and actual human investigation on held-out people and games."""
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json,sys
import numpy as np
from records import records
p=Path(__file__).parent
rows=records(*sys.argv[1:])
paths=[(i,i+1,j) for i in (1,5,9,13) for j in (i+2,i+3)]
leaves=[path[-1] for path in paths]
values=(-10,-5,5,10)
def split(x):return int(sha256(str(x).encode()).hexdigest(),16)%2
train=[r for r in rows if split(r[0])==0 and split(r[2])==0]
test=[r for r in rows if split(r[0])==1 and split(r[2])==1]
def check(rs):
    return [len(rs),len(set(id for id,_,_ in rs)),len(set(w for _,_,w in rs))]
def observe(t):
    return dict(t['reveals'])
# Unknown terminal values are independent of other revealed rewards in the generating model.
# A cost of one point per new private inspection is an experimental resource assumption.
cost=1
@lru_cache(None)
def plan(best,n):
    stop=max(best,0) if n else best
    if n:
        more=sum(plan(max(best,x),n-1)[0] for x in values)/4-cost
        if more>stop:return more,True
    return stop,False

def search(w,known,order):
    """Resolve all ties and probe choices uniformly, or inspect the advised leaf first."""
    @lru_cache(None)
    def run(mask,first):
        seen=[i for i in range(8) if mask>>i&1]
        unseen=[i for i in range(8) if not mask>>i&1]
        best=max((w[leaves[i]] for i in seen),default=-20)
        probe=plan(best,len(unseen))[1]
        if first and order is not None and order in unseen:probe=True
        if probe:
            cand=[order] if first and order in unseen else unseen
            out=np.mean([run(mask|1<<i,False) for i in cand],axis=0)
            return out[0],out[1],out[2]+1
        if unseen and best<0:cand=unseen
        else:cand=[i for i in seen if w[leaves[i]]==best]
        return (np.mean([w[leaves[i]] for i in cand]),np.mean([sum(w[j] for j in paths[i]) for i in cand]),0)
    return np.array(run(sum(1<<i for i in range(8) if leaves[i] in known),True))
@lru_cache(None)
def evaluate_search(w,mask,rec):
    return search(w,{leaves[i] for i in range(8) if mask>>i&1},rec)
def scores(rs):
    logs=[]
    for pid,t,w in rs:
        idx=leaves.index(t['route'][-1]);k=observe(t)
        assert tuple(t['route'][1:])==paths[idx]
        assert len(k)==len(t['reveals'])
        mask=sum(1<<i for i,l in enumerate(leaves) if l in k)
        direct=evaluate_search(w,0,None)
        hint=evaluate_search(w,0,idx)
        packet=evaluate_search(w,mask,None)
        human=np.array([w[leaves[idx]],t['score'],0.])
        logs.append((pid,w,dict(direct=direct,hint=hint,packet=packet,human=human),len(k)))
    return logs
tr=scores(train);te=scores(test)
def summarize(rs):
    out={}
    for alg in ('direct','hint','packet','human'):
        a=np.stack([d[alg] for _,_,d,_ in rs])
        human_work=np.mean([n for _,_,_,n in rs]) if alg!='direct' else 0
        out[alg]=dict(private_gross=a[:,0].mean(),human_route=a[:,1].mean(),new_work=a[:,2].mean(),
            founder_net=(a[:,0]-a[:,2]).mean(),contributor_work=human_work,
            joint_work_net=(a[:,0]-a[:,2]).mean()-human_work)
    return out
# Compare pre-disclosure binding-or-independent offers. Also compare broader menus.
learn=summarize(tr);audit=summarize(te)
menus={}
for key,menu in [('binding_or_direct',['human','direct']),('all',['human','direct','hint','packet'])]:
    chosen=max(menu,key=lambda j:learn[j]['founder_net'])
    menus[key]=dict(selected=chosen,test_net=audit[chosen]['founder_net'])
res=dict(raw_sha256=sha256(Path(sys.argv[1]).read_bytes()).hexdigest(),compact_sha256=sha256(Path(sys.argv[2]).read_bytes()).hexdigest(),
       aligned=len(rows),train=check(train),test=check(test),training=learn,evaluation=audit,menus=menus,
       direct_theory=plan(-20,8)[0])
(p/'results.json').write_text(json.dumps(res,indent=2)+'\n');print(res)
