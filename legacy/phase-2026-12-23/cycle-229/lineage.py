"""Exact decision and inheritance comparison on six indistinguishable physical frames."""
from fractions import Fraction
from functools import lru_cache
from itertools import permutations
import json

frames=tuple(range(6))
amendments=(1,3,2,5,4,1)  # original even addresses divided by two
def outcomes(world,action,amendment):
    return (int(action==(-world)%6),int(action==(amendment-world)%6))

def successors(worlds,action,amendment,feedback):
    children={}
    for w in worlds:
        f,h=outcomes(w,action,amendment)
        signal=(f,h if feedback else None)
        children.setdefault(signal,[]).append(w)
    return list(map(tuple,children.values()))

def design(agenda,feedback,priority,zero_b=False):
    # Scores are sums over possible initial worlds, each with unit weight.
    @lru_cache(None)
    def solve(worlds,t):
        if t==len(agenda):return (0,0),-1
        best=None
        for a in (-1,*frames):  # hold the unit, or make one actual dispatch
            payments=[outcomes(w,a,agenda[t]) for w in worlds]
            if zero_b and any(h for f,h in payments):continue
            f,h=map(sum,zip(*payments))
            for group in successors(worlds,a,agenda[t],feedback):
                (fc,hc),_=solve(group,t+1)
                f+=fc
                h+=hc
            key={'private_min':(f,-h),'private_max':(f,h),'human':(h,f)}[priority]
            if best is None or key>best[0]:best=key,(f,h),a
        return best[1:]
    return solve

def replay(solve,agenda,feedback):
    # Run each realized lineage, passing its posterior to the next decision maker.
    records=[]
    for w in frames:
        worlds=frames
        events=[]
        for t,m in enumerate(agenda):
            _,a=solve(worlds,t)
            f,h=outcomes(w,a,m)
            signal=(f,h if feedback else None)
            posterior=tuple(k for k in worlds if (outcomes(k,a,m)[0],outcomes(k,a,m)[1] if feedback else None)==signal)
            assert w in posterior
            events.append((a,f,h,len(posterior)))
            worlds=posterior
        records.append(events)
    counts=[sum(row[j] for path in records for row in path) for j in (1,2)]
    assert tuple(counts)==solve(frames,0)[0]
    return dict(earnings=[str(Fraction(x,6)) for x in counts],
                grounded_by_round=[sum(path[t][3]==1 for path in records) for t in range(len(agenda))],
                ever_served=sum(any(row[2] for row in path) for path in records),
                paths=records)

def blind_oracle(agenda):
    # With only founder acknowledgments, no miss identifies more than one
    # cash location. Testing without replacement then exploiting is optimal.
    return sum(max(0,len(agenda)-k) for k in range(6))

def main():
    result={}
    for feedback in (False,True):
        for priority in ('private_min','private_max','human'):
            for zero_b in ((False,True) if priority=='private_min' else (False,)):
                solve=design(amendments,feedback,priority,zero_b)
                result[str((feedback,priority,zero_b))]=replay(solve,amendments,feedback)
                if not feedback and priority.startswith('private') and not zero_b:
                    assert solve(frames,0)[0][0]==blind_oracle(amendments)
    # Each of 120 previously unselected orders of five distinct amendments.
    # The learner is told the agenda in each case (same planning information).
    distribution={}
    for agenda in permutations(range(1,6)):
        low=design(agenda,True,'private_min')(frames,0)[0]
        high=design(agenda,True,'private_max')(frames,0)[0]
        human=design(agenda,True,'human')(frames,0)[0]
        key=str((low,high,human))
        distribution[key]=distribution.get(key,0)+1
    return dict(main=result,orders=distribution)
if __name__=='__main__':print(json.dumps(main(),indent=2))
