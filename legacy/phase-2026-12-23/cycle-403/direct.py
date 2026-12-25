"""Matched direct test planner. Expected query count for an opaque source history."""
from functools import cache
from pathlib import Path
import sys,json
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'cycle-397'))
from organism import sample
from transfer import decode,total
def plan(groups,rows,w):
    @cache
    def solve(ids):
        if len({tuple(rows[i]) for i in ids})==1:
            return 0,('end',rows[ids[0]])
        opts=[]
        for t in range(len(rows[0])):
            left=tuple(i for i in ids if not rows[i][t])
            right=tuple(i for i in ids if rows[i][t])
            if not left or not right:continue
            a,l=solve(left);b,r=solve(right)
            opts.append((sum(w[i] for i in ids)+a+b,(t,l,r)))
        return min(opts,key=lambda v:v[0])
    trees={};cost=0
    for g in set(groups):
        v,trees[g]=solve(tuple(i for i in range(len(w)) if groups[i]==g));cost+=v
    return trees,cost
def score(trees,groups,rows,w):
    steps=0
    for i,weight in enumerate(w):
        tree=trees[groups[i]]
        while tree[0]!='end':
            t=tree[0];tree=tree[1+rows[i][t]];steps+=weight
        assert tree[1]==rows[i]
    return steps
def enumerate_depths(rows,ids):
    # List achievable depth vectors for complete reduced decision trees.
    if len({tuple(rows[i]) for i in ids})==1:return {tuple(0 for _ in ids)}
    found=set()
    for col in zip(*(rows[i] for i in ids)):
        if len(set(col))<2:continue
        sections=[tuple(i for i,bit in zip(ids,col) if bit==v) for v in (0,1)]
        for l in enumerate_depths(rows,sections[0]):
            for r in enumerate_depths(rows,sections[1]):
                depths=dict(zip(sections[0]+sections[1],l+r))
                found.add(tuple(1+depths[i] for i in ids))
    return found
def weights(years):
    data=sample(years)
    return [sum(n for (i,j),n in data.items() if i==k) for k in range(8)]
record=json.loads((here.parent/'cycle-397/results.json').read_text())
out={}
for name,c,train,late in [('restaurant',record['child'],weights({'1996','1997'}),weights({'1999'})),
                          ('archive',record['archive']['child'],[1]*9,[1]*9)]:
    groups,rows=decode(c)
    trees,opt=plan(groups,rows,train)
    enumerated=0
    for group in set(groups):
        ids=tuple(i for i in range(len(groups)) if groups[i]==group)
        ds=enumerate_depths(rows,ids)
        enumerated+=min(sum(train[i]*n for i,n in zip(ids,seq)) for seq in ds)
    assert enumerated==score(trees,groups,rows,train)==opt
    out[name]={}
    for phase,w in [('design',train),('replay',late)]:
        out[name][phase]=dict(exact_direct=score(trees,groups,rows,w),
                              inherited=total([1,1,0],groups,rows,w),
                              generic_balanced=total([1,1,1],groups,rows,w))
print(json.dumps(out,indent=2))
