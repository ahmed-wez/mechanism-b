"""Synthesize a follow-up investigation after the commissioned target changes to causation."""
from functools import lru_cache
from itertools import permutations
from statistics import mean
from study import worlds,K,seq,L,marks,harm
def procedure(mode,i,j):
    signals=marks if mode=='dense' else (marks!=0).astype(int)
    @lru_cache(None)
    def build(ids):
        answers={bool(worlds[k][j]>>i&1) for k in ids}
        if len(answers)==1:return next(iter(answers))
        pos=sum(bool(worlds[k][j]>>i&1) for k in ids)
        candidates=[]
        for a in range(1,len(seq)):
            groups={}
            for k in ids:groups.setdefault(int(signals[a,k]),[]).append(k)
            if len(groups)<2:continue
            left=0
            for g in groups.values():
                p=sum(bool(worlds[k][j]>>i&1) for k in g)
                left+=p*(len(g)-p)
            gain=pos*(len(ids)-pos)-left
            candidates.append((gain/int(L[a]),-int(L[a]),-a,a,groups))
        _,_,_,a,gs=max(candidates,key=lambda z:z[:3])
        return a,{out:build(tuple(g)) for out,g in gs.items()}
    base=build(tuple(range(K)))
    pilot=seq.index((0,1,2,3))
    groups={}
    for k in range(K):groups.setdefault(int(signals[pilot,k]),[]).append(k)
    inherited={out:build(tuple(g)) for out,g in groups.items()}
    def execute(tree,k):
        reads=strikes=0
        while not isinstance(tree,bool):
            a,children=tree
            reads+=int(L[a]);strikes+=int(harm[a,k])
            tree=children[int(signals[a,k])]
        assert tree==bool(worlds[k][j]>>i&1)
        return reads,strikes
    return [(execute(base,k),execute(inherited[int(signals[pilot,k])],k)) for k in range(K)]
for mode in ('dense','sparse'):
    rows=[r for i,j in permutations(range(4),2) for r in procedure(mode,i,j)]
    print(mode,'cases',len(rows),'reset / inherited follow-up, mean ops,harm',
          [[mean(z[a][b] for z in rows) for b in (0,1)] for a in (0,1)])
