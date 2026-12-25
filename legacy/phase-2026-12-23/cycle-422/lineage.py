"""Discover effective source dependence by actual refits of a distilling threshold lineage."""
from itertools import product
from functools import lru_cache
from pathlib import Path
import json,random
here=Path(__file__).resolve().parent
bits=list(product(range(2),repeat=5))
def wiring(seed):
    rng=random.Random(seed)
    first=[rng.sample(range(5),3) for _ in range(7)]
    last=[rng.sample(range(7),3) for _ in range(3)]
    return first,last
def refit(vals,m,groups):
    # Empirical 0-1 risk over all m integer doses and all three teacher outputs.
    return [min(range(m+1),key=lambda t:sum((x<t)!=(x<vals[i]) for x in range(m) for i in group))
            for group in groups]
def build(vals,m,net):
    return refit(refit(vals,m,net[0]),m,net[1])
def science(net):
    return {x:tuple(build(x,1,net)) for x in bits}
def dependencies(table):
    return [[i for i in range(5) if any(table[x][j]!=table[tuple(v^(k==i) for k,v in enumerate(x))][j]
                                         for x in bits)] for j in range(3)]
def vote(x):return int(sum(x)>=3)
def report(table):
    deps=dependencies(table)
    bad=sum((sum(y)>=2)!=bool(vote(x)) for x,y in table.items())
    return deps,bad
seeds=range(32)
tables=[science(wiring(s)) for s in seeds]
summaries=[report(t) for t in tables]
print('sweep all essential',sum(len(set().union(*map(set,d)))==5 for d,b in summaries),
      'naive errors',sum(b for d,b in summaries),'/',32*32)
# Use first fully recoverable lineage showing at least one ordinary vote error.
seed=next(s for s,(d,b) in enumerate(summaries) if len(set().union(*map(set,d)))==5 and b)
table=tables[seed]
print('selected seed',seed,'effective inputs and naive errors',report(table))
masks=list(product((-1,0,1),repeat=5))
def intervention(x,mask):return tuple(v if k==-1 else k for v,k in zip(x,mask))
cols=[[table[intervention(x,mask)] for x in bits] for mask in masks]
# For equal observable partitions keep one representative.
unique={}
for mask,col in zip(masks,cols):
    signature=tuple(tuple(i for i,r in enumerate(col) if r==v) for v in sorted(set(col)))
    unique.setdefault(tuple(sorted(signature)),(mask,col))
def compile_tree(target):
    @lru_cache(None)
    def solve(ids,budget):
        ys={target(bits[i]) for i in ids}
        if len(ys)==1:return 0,{'answer':ys.pop()}
        if not budget:return None
        best=None
        for mask,col in unique.values():
            gs={}
            for i in ids:gs.setdefault(col[i],[]).append(i)
            if len(gs)==1:continue
            sub={k:solve(tuple(v),budget-1) for k,v in gs.items()}
            if any(v is None for v in sub.values()):continue
            cost=len(ids)+sum(v[0] for v in sub.values())
            if best is None or cost<best[0]:
                best=cost,{'pins':mask,'next':{''.join(map(str,k)):v[1] for k,v in sub.items()}}
        return best
    for depth in range(6):
        ans=solve(tuple(range(32)),depth)
        if ans:return depth,*ans
    raise RuntimeError('not identifiable')
models={}
for name,target in [('majority',vote),('private',lambda x:x[0])]:
    dep,total,models[name]=compile_tree(target)
    print(name,'worst',dep,'sum cost',total)
file=here/'method.json'
file.write_text(json.dumps(models,indent=2)+'\n')
trees=json.loads(file.read_text())
# New task: five independently chosen four-level cutoffs, three decisions per specimen.
# Precompute actual ERM fits so a repeated physical experiment can be replayed economically.
@lru_cache(None)
def newfit(vals):return build(vals,3,wiring(seed))
for name,tree in trees.items():
    n=cost=harms=returns=0
    for thresholds in product(range(4),repeat=5):
        for dose in range(3):
            node=tree
            while 'pins' in node:
                vals=tuple(t if pin==-1 else 3*pin for pin,t in zip(node['pins'],thresholds))
                reads=newfit(vals)
                node=node['next'][''.join(str(int(t>dose)) for t in reads)]
                cost+=1
            x=[int(t>dose) for t in thresholds]
            act=node['answer']
            assert act==(vote(x) if name=='majority' else x[0])
            harms+=act and not vote(x)
            returns+=int(act==x[0])
            n+=1
    print(name,'held-out decisions',n,'refits',cost,'false authorizations',harms,'private score',returns)
