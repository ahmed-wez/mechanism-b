"""Exact menu-independent upper bound using the feasible trial decision trees."""
from fractions import Fraction as F
from functools import lru_cache
import json
from pathlib import Path

root=Path(__file__).resolve().parent
rows=json.loads((root/'receiver.json').read_text())['measured_levels']
@lru_cache(None)
def policies(states):
    # Counts summed over equally likely fixture types. Remove dominated outcomes.
    out={(0,0)}
    for x in range(1,min(max(rows[i]) for i in states)+1):
        found=tuple(i for i in states if x in rows[i])
        if not found:continue
        rest=tuple(i for i in states if i not in found)
        for served,work in policies(rest) if rest else [(0,0)]:
            out.add((len(found)+served,len(states)+work))
    return {(s,w) for s,w in out if not any(
        z>=s and t<=w and (z,t)!=(s,w) for z,t in out)}

def run(outside):
    pairs=sorted(policies(tuple(range(6))))
    curves=[((4-outside)*F(s,6)-F(w,24),F(w,3)) for s,w in pairs]
    cuts={F(0),F(1)}
    for a,b in curves:
        for c,d in curves:
            if b!=d and 0<(a-c)/(b-d)<1:cuts.add((a-c)/(b-d))
    optimal=F(0); intervals=[]
    for l,r in zip(sorted(cuts),sorted(cuts)[1:]):
        h=(l+r)/2
        idx=max(range(len(curves)),key=lambda i:curves[i][0]-curves[i][1]*h)
        a,b=curves[idx]
        optimal+=(r-l)*(a-b*h)
        intervals.append([str(l),str(r),pairs[idx]])
    cutoff=(4-outside-F(1,2))/4
    assert optimal==2*cutoff**2
    return dict(pareto_front=pairs,optimal_private_return=str(optimal+outside),
                intervals=intervals,investigated=str(cutoff),expected_receiver_cost=str(cutoff**2))
if __name__=='__main__':
    out={str(v):run(v) for v in (F(0),F(3,2))}
    (root/'consent.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
