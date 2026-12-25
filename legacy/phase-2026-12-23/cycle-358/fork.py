"""Exact experiment design and successor construction under simultaneous local observations."""
from itertools import product
from functools import cache
from collections import Counter
import json

cells=list(product(range(2), repeat=2))
worlds=list(product(range(2),repeat=4))
rules=list(product((-1,0,1),repeat=4))
def outcomes(rule):
    a,b=rule[:2],rule[2:]
    return tuple(-1 if min(a[x],b[y])<0 else a[x]^b[y] for x,y in cells)
effects={outcomes(r):r for r in rules}

def design(budget,mode):
    @cache
    def recurse(group,b):
        best=None
        for effect,rule in effects.items():
            got=sum(z==worlds[i][k] for i in group for k,z in enumerate(effect))
            harm=sum(z>=0 and z!=worlds[i][k] for i in group for k,z in enumerate(effect))
            score=(got,-harm) if mode=='accuracy' else (-harm,got)
            if best is None or score>best[0]:best=(score,('child',rule))
        if b:
            for k in range(4):
                zero=tuple(i for i in group if worlds[i][k]==0)
                one=tuple(i for i in group if worlds[i][k]==1)
                if zero and one:
                    a,l=recurse(zero,b-1);v,r=recurse(one,b-1)
                    score=tuple(x+y for x,y in zip(a,v))
                    if score>best[0]:best=score,(k,l,r)
        return best
    _,tree=recurse(tuple(range(16)),budget)
    records=[]
    for world in worlds:
        branch=tree;reads=0
        while branch[0]!='child':
            q=branch[0];branch=branch[1+world[q]];reads+=1
        # Individually serialized children get only their procedure and their local bit.
        a,b=json.loads(json.dumps([branch[1][:2],branch[1][2:]]))
        good=bad=0
        for k,(x,y) in enumerate(cells):
            if a[x]!=-1 and b[y]!=-1:
                if a[x]^b[y]==world[k]:good+=1
                else:bad+=1
        records.append([reads,good,bad,4-good-bad])
    return dict(tree=tree,means=[sum(col)/16 for col in zip(*records)],records=records)

# Cover every scientific world by a child-pair attaining its own safe-service optimum.
def cover():
    coverage={}
    for e,r in effects.items():
        win=0
        for i,f in enumerate(worlds):
            service=sum(z>=0 for z in e)
            if service==(2 if sum(f)%2 else 4) and all(z<0 or z==f[k] for k,z in enumerate(e)):
                win|=1<<i
        if win:coverage[win]=r
    @cache
    def solve(uncovered):
        if not uncovered:return ()
        first=uncovered & -uncovered
        return min(((subset,)+solve(uncovered & ~subset) for subset in coverage if subset&first),key=len)
    chosen=solve((1<<16)-1)
    return [coverage[s] for s in chosen]
if __name__=='__main__':
    results={mode:[design(b,mode) for b in range(5)] for mode in ('safe','accuracy')}
    results['packet_library']=cover()
    print(json.dumps(results,indent=2))
