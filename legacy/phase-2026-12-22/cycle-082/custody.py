"""Independent blinded specimens: synthesize and verify nonadaptive calibration schedules."""
from itertools import combinations,product
from math import ceil
import json

def observation(cell,fault,load):
    return load ^ int(cell==fault)
def classes(n,edges):
    by={}
    for fault in range(n):
        trace=[]
        for a,b in edges:
            # Record whether the two readings disagree. The raw first reading
            # is fair for both fault alternatives on a new independent parcel.
            outcomes={observation(a,fault,y)!=observation(b,fault,y) for y in (0,1)}
            assert len(outcomes)==1
            trace.append(outcomes.pop())
        by.setdefault(tuple(trace),[]).append(fault)
    return list(by.values())
def qualifies(groups,goal):
    if goal=='full':return all(len(g)==1 for g in groups)
    if goal=='public':return all(len({j//2 for j in g})==1 for g in groups)
    return all(len({j//2 for j in g})==len(g) for g in groups)

def design(d,goal):
    n=2*d
    if goal=='public':return [(2*p,2*p+1) for p in range(d-1)]
    if goal=='local':
        evens=list(range(0,n,2))
        if d%2:evens.append(n)
        return list(zip(evens[::2],evens[1::2]))
    # Leave one isolated possibility. Separate all other cells in triples,
    # using the known normal read n for leftover cells.
    available=list(range(1,n));edges=[]
    while len(available)>=3:
        a,b,c=available[:3];del available[:3]
        edges.extend(((a,b),(b,c)))
    edges.extend((v,n) for v in available)
    return edges

def exhaustive(d):
    n=2*d;choices=list(combinations(range(n+1),2));target=('local','public','full');found={}
    for k in range(n):
        for trial in combinations(choices,k):
            groups=classes(n,trial)
            for g in target:
                if g not in found and qualifies(groups,g):found[g]=k
            if len(found)==3:return found
    raise AssertionError('no calibration schedule')
def run():
    rows=[]
    for d in range(2,10):
        analytical={'local':ceil(d/2),'public':d-1,'full':ceil(2*(2*d-1)/3)}
        for goal,k in analytical.items():
            plan=design(d,goal)
            assert len(plan)==k and qualifies(classes(2*d,plan),goal)
        row=dict(phases=d,pair_experiments=analytical)
        if d<=3:
            row['exhaustive']=exhaustive(d);assert row['exhaustive']==analytical
        rows.append(row)
    return rows
if __name__=='__main__':print(json.dumps(run(),indent=2))
