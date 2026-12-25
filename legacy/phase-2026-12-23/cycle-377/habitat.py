"""Exact branching-policy search with local damage, shared damage, or an outside nursery."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations_with_replacement,permutations
from pathlib import Path
import sys,json
import numpy as np
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'cycle-376'))
from families import TABLES,exact_physical_weights,Scientist,commission,weights
pairs=list(combinations_with_replacement(range(5),2))
def model(law,risk,ecology):
    ix=np.flatnonzero(law);b=TABLES[ix];mass=law[ix];n=int(sum(mass))
    u=np.column_stack((np.zeros(len(ix),int),b[:,::2]))
    h=np.column_stack((np.zeros(len(ix),int),b[:,risk]))
    a,c=np.array(pairs).T
    damage=np.maximum(h[:,a],h[:,c]); births=u[:,a]+u[:,c]
    if ecology=='shared':alive=births*(1-damage)
    elif ecology=='local':alive=u[:,a]*(1-h[:,a])+u[:,c]*(1-h[:,c])
    elif ecology=='refuge':alive=births*(1-damage)+damage*(births>0)
    else:raise ValueError(ecology)
    full=tuple(range(len(ix)))
    @lru_cache(None)
    def options(g):
        j=list(g); counts=np.stack((mass[j]@(alive[j]==0),mass[j]@(alive[j]==2),mass[j]@damage[j]),axis=1)
        return [tuple(map(int,row)) for row in counts]
    @lru_cache(None)
    def splits(g):
        out=[]
        for site in range(8):
            children=tuple(tuple(k for k in g if b[k,site]==v) for v in (0,1))
            if all(children):out.append((site,*children))
        return out
    def solve(depth,safe):
        q=F(1)
        def search(q,sign,ignore_fitness=False):
            def key(item):
                a,bb,h=item[0]
                return (0 if ignore_fitness else a*q.denominator-bb*q.numerator,sign*h)
            @lru_cache(None)
            def opt(g,d):
                opts=[(z,('act',*p)) for z,p in zip(options(g),pairs) if not safe or z[2]==0]
                if d:
                    for site,g0,g1 in splits(g):
                        z,l=opt(g0,d-1);w,r=opt(g1,d-1)
                        opts.append((tuple(a+b for a,b in zip(z,w)),('read',site,l,r)))
                return min(opts,key=key)
            return opt(full,depth)
        while True:
            val,tree=search(q,1);a,bb,h=val
            # Barren physical worlds preclude a deterministic single child here.
            assert a>0
            if a*q.denominator>=bb*q.numerator:break
            q=F(a,bb)
        if q==1:val,tree=search(q,1,True)
        high,high_tree=search(q,-1,q==1)
        return dict(q=str(q),hmin=val[2]/n,hmax=high[2]/n,tree=tree,high_tree=high_tree)
    return solve

if __name__=='__main__':
    law=exact_physical_weights()
    rows=[]
    for risk in permutations((1,3,5,7)):
        row=dict(pair=risk)
        for eco in ('shared','local','refuge'):
            solve=model(law,risk,eco);out=[]
            for d in (range(9) if eco=='shared' else (2,8)):
                out.append(dict(d=d,private=solve(d,False),safe=solve(d,True)))
            row[eco]=out
        rows.append(row)
    print(json.dumps(rows,indent=1))
