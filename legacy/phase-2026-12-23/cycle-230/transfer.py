"""Rebuild the two-board witness independently and damage one previously usable cell."""
from functools import lru_cache
from collections import Counter
import json
from workshop import placements,solve

boards=((3,3),(4,4))
# Separate implementation: enumerate only beneficiary layouts, solve remaining
# domino capacity by bipartite augmenting paths, never by the packing recursion.
def domino(board,free):
    w,h=board
    mates={}
    def augment(u,seen):
        x,y=u%w,u//w
        for i,j in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
            v=i+w*j
            if 0<=i<w and 0<=j<h and free>>v&1 and v not in seen:
                seen.add(v)
                if v not in mates or augment(mates[v],seen):
                    mates[v]=u
                    return True
        return False
    return sum(augment(u,set()) for u in range(w*h) if free>>u&1 and (u%w+u//w)%2==0)

@lru_cache(None)
def spectrum(board,h,free):
    items=placements(board,h)
    values={}
    def walk(start,remaining,n):
        values.setdefault(n,set()).add(domino(board,remaining))
        for i in range(start,len(items)):
            m=items[i]
            if m&remaining==m:walk(i+1,remaining^m,n+1)
    walk(0,free,0)
    return values

def score(h,free):
    s=[spectrum(b,h,x) for b,x in zip(boards,free)]
    n=sum(max(v) for v in s)
    left,right=(v[max(v)] for v in s)
    founder={a+b for a in left for b in right}
    return n,min(founder),max(founder)

def run():
    full=[(1<<(w*h))-1 for w,h in boards]
    baseline=solve(*boards,'D','S')
    templates=baseline['frontier'][baseline['human'][1]][1]
    assert score('S',full)[::2]==tuple(reversed(baseline['human']))
    defects=Counter(); amendments={}
    for i,board in enumerate(boards):
        for j in range(board[0]*board[1]):
            free=full.copy();free[i]^=1<<j
            h,_,f=score('S',free)
            fixed=[sum(k==t and (mask&space)==mask for pcs,space in zip(templates,free)
                       for k,mask in pcs) for t in (0,1)]
            defects['cases']+=1
            if (h,f)>(fixed[1],fixed[0]):defects['repair_strict_lex_gain']+=1
            if h>fixed[1]:defects['repair_more_beneficiary']+=1
            defects['beneficiary_gain_sum']+=h-fixed[1]
            defects['founder_change_sum']+=f-fixed[0]
    for new in ('I','L','O','T','S'):
        h,lo,hi=score(new,full)
        assert [hi,h]==solve(*boards,'D',new)['human']
        amendments[new]=dict(h=h,min_domino_after_h_optimal=lo,max_domino_after_h_optimal=hi)
    return dict(defects=defects,amendments=amendments,
                witness_frontier={k:v[0] for k,v in baseline['frontier'].items()})
if __name__=='__main__':print(json.dumps(run(),indent=2))
