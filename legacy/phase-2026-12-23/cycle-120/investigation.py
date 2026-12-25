"""Exact strategic experiments, finite action charters and timing of voluntary commitment."""
from fractions import Fraction as F
from itertools import product,combinations
import json
from functools import lru_cache

def subsets(items):
    for size in range(len(items)+1):yield from combinations(items,size)

@lru_cache(None)
def investigate(k,x,menu,role,experiments):
    # Payoffs in order: current private scientist, founder with a physical asset, beneficiary objective.
    worlds=list(product(range(2),range(k)))
    options=(-1,)+menu
    def returns(a,z,q):
        if a==-1:return (0,0,0)
        if x:
            v=(4*k if q==x-1 else -4*k) if a==x+1 else -1
            return (v,v,v)
        if a<2:
            v=2*int(z==a)
            return (v,v,v)
        v=4 if q==a-2 else -4
        return (v,v-2,v-3)
    outcomes=[]
    for e in experiments:
        cost={'none':0,'Z':F(1,10),'Q':F(21,10)-F(3,2*k)}[e]
        groups={}
        for z,q in worlds:groups.setdefault({'none':0,'Z':z,'Q':q}[e],[]).append((z,q))
        total=[-cost]*3
        for cells in groups.values():
            choices=[]
            for a in options:
                vals=[returns(a,*w) for w in cells]
                choices.append(tuple(sum(row[j] for row in vals) for j in range(3)))
            # Among private ties grant the greatest founder payoff, a favorable baseline.
            best=max(choices,key=lambda v:(v[role],v[1],v[2]))
            total=[t+F(y,len(worlds)) for t,y in zip(total,best)]
        outcomes.append((tuple(total),e))
    return max(outcomes,key=lambda r:(r[0][role],r[0][1],r[0][2]))

E=('none','Z','Q')
def run(k):
    all_actions=tuple(range(k+2));xs=list(range(k+1))
    def val(x,m,role=0,exp=E):return investigate(k,x,tuple(sorted(m)),role,exp)
    target=[val(x,all_actions,2) for x in xs]
    avg=lambda rows,j:sum(r[0][j] for r in rows)/len(rows)
    # Stronger than terminal charters alone: all global whitelists of both queries and terminal actions.
    best=(-100,None,None)
    for m in subsets(all_actions):
        for q in [(),('Z',),('Q',),('Z','Q')]:
            exp=('none',)+q
            v=avg([val(x,m,0,exp) for x in xs],1)
            if v>best[0]:best=(v,m,exp)
    # Both charters permit the standard assay and its two standard actions; split specialist rights.
    menus=[(0,1)+tuple(i for i in all_actions[2:] if i%2==r) for r in (0,1)]
    early=[max([val(x,m) for m in menus],key=lambda r:(r[0][0],r[0][1])) for x in xs]
    late=[val(x,all_actions) for x in xs]
    assert all(early[x]==target[x] for x in xs)
    assert best[0]<avg(target,1)
    assert avg([val(x,all_actions,1) for x in xs],1)==avg(target,1)
    # Check target on all proper context subsets using the smallest compatible terminal menu.
    incompatible=[]
    for group in subsets(tuple(xs)):
        menu=tuple(sorted(set(a for x in group for a in ((0,1) if x==0 else (x+1,)))))
        if any(val(x,menu)!=target[x] for x in group):incompatible.append(group)
    assert incompatible==[tuple(xs)]
    return dict(k=k,contexts=len(xs),first_incompatible_size=len(incompatible[0]),
                best_single_global_charter=str(best[0]),global_actions=best[1],global_experiments=best[2],
                human_founder_value=str(avg(target,1)),early_private_value_to_founder=str(avg(early,1)),
                late_private_value_to_founder=str(avg(late,1)),central_experiments=[early[0][1],late[0][1]],
                central_early=[str(y) for y in early[0][0]],central_late=[str(y) for y in late[0][0]])
if __name__=='__main__':print(json.dumps([run(k) for k in (2,3,4,5)],indent=2))
