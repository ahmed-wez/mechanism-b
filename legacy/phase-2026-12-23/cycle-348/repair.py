"""Compile contingent optimal-service certificates from censored parental records."""
from itertools import permutations,product
from functools import lru_cache
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-346'))
from revision import load

@lru_cache(None)
def tables(floors):
    worlds=np.array(list(product(range(1,6),repeat=3)))
    gain=np.maximum(worlds[:,None,:]-np.array(floors),0)
    private=abs(worlds[:,None,:]-3)*(gain>0)
    return worlds,gain,private

def inherited(row):
    b=tuple(map(int,row[:3]));s=tuple(map(int,row[3:]))
    return b,tuple(v if v>max(b) else 0 for v in s),s

@lru_cache(None)
def designer(b,history,contexts,role,weights=()):
    worlds,h,p=tables(contexts)
    feasible=np.ones(len(worlds),bool)
    for i,v in enumerate(history):
        feasible &= worlds[:,i]==v if v else worlds[:,i]<=max(b)
    mass=np.array(weights) if weights else np.ones(len(worlds))
    criteria={'H':[h],'P':[p],'HP':[h,p]}[role]
    masks=np.concatenate([m==m.max(2,keepdims=True) for m in criteria],axis=1)
    @lru_cache(None)
    def solve(ids):
        ids=np.array(ids)
        common=masks[ids].all(0)
        if common.any(1).all():
            # A different correct policy for each role/context is allowed.
            return (0,0.,None,common.argmax(1).tolist())
        opts=[]
        for j in range(3):
            values=worlds[ids,j];unique=np.unique(values)
            if len(unique)<2:continue
            children={int(z):solve(tuple(ids[values==z])) for z in unique}
            worst=1+max(c[0] for c in children.values())
            avg=1+sum(mass[ids[values==z]].sum()/mass[ids].sum()*c[1] for z,c in children.items())
            opts.append((worst,avg,j,children))
        return min(opts,key=lambda z:z[:3])
    return solve(tuple(np.flatnonzero(feasible)))

def execute(tree,s):
    reads=0
    while tree[2] is not None:
        reads+=1;tree=tree[3][s[tree[2]]]
    return reads,tree[3]

def trial(y):
    rows=[]
    for r in y:
        b,hist,s=inherited(r)
        futures=tuple(sorted(set(permutations(b))))
        entry=dict(accepted=sum(v!=0 for v in hist),contexts=len(futures))
        for role in ['H','P','HP']:
            tree=designer(b,hist,futures,role)
            reads,actions=execute(tree,s)
            for k,objective in enumerate(role):
                for n,f in enumerate(futures):
                    human=np.maximum(np.array(s)-f,0)
                    score=human if objective=='H' else abs(np.array(s)-3)*(human>0)
                    assert score[actions[k*len(futures)+n]]==max(score)
            late=[execute(designer(b,hist,(f,),role),s)[0] for f in futures]
            entry[role]=dict(worst=tree[0],reads=reads,late=float(np.mean(late)))
        # No-reference policy trusts the floor as the rating of a rejected item.
        imp=np.array([v or max(b) for v in hist])
        lost=[];error=[]
        for f in futures:
            actual=np.maximum(np.array(s)-f,0)
            chosen=np.argmax(np.maximum(imp-f,0))
            lost.append(float(actual.max()-actual[chosen]))
            error.append(lost[-1]>0)
        entry.update(imputed_regret=float(np.mean(lost)),imputed_failure=float(np.mean(error)))
        rows.append(entry)
    return rows
if __name__=='__main__':
    ys,ids,digest=load(sys.argv[1])
    output=[]
    for y in ys:
        r=trial(y)
        output.append(dict(n=len(r),metrics={role:{m:float(np.mean([a[role][m] for a in r])) for m in ['worst','reads','late']} for role in ['H','P','HP']},
            certified_without_reads={role:sum(a[role]['worst']==0 for a in r) for role in ['H','P','HP']},
            joint_extra_worst=sum(a['HP']['worst']>a['H']['worst'] for a in r),
            regret=np.mean([a['imputed_regret'] for a in r]),failure=np.mean([a['imputed_failure'] for a in r])))
    print(json.dumps(dict(items=ids,digest=digest,groups=output),indent=2))
