"""Independent checks of matching/cover equality and the effect of missing intake."""
from itertools import product
import json
from intake import subsets, schedules, aliases


def certify(jobs, blocked):
    voters=list(range(len(jobs)))
    slots=sorted(set().union(*map(set,jobs))) if jobs else []
    # Any cover is determined up to redundancy by a chosen left subset and
    # all neighbors of the remaining left vertices.
    dual=min((len(left)+len(right),left,right) for left in subsets(voters)
             for right in [tuple(sorted({p for i in voters if i not in left for p in jobs[i]}))])
    best=[]
    def match(i,used,pairs):
        nonlocal best
        if i==len(jobs):
            if len(pairs)>len(best):best=pairs
            return
        match(i+1,used,pairs)
        for slot in jobs[i]:
            if slot not in used:
                match(i+1,used|{slot},pairs+[(i,slot)])
    match(0,set(blocked),[])
    assert all(i in dual[1] or s in dual[2] for i,opts in enumerate(jobs) for s in opts)
    assert len(set(s for _,s in best))==len(best)
    assert all(s in jobs[i] and s not in blocked for i,s in best)
    return dual[0]-len(best),best,dual[1:]


if __name__=='__main__':
    cases=0
    ports=((0,1),(1,2),(2,3),(0,3))
    for w,port in product(aliases(4),range(4)):
        for cohort in subsets(range(4)):
            if not cohort:continue
            jobs=[tuple({w[j] for j in ports[i]}) for i in cohort]
            gap,*_=certify(jobs,(w[port],))
            before=schedules(tuple(range(4)),jobs,())
            after=schedules(tuple(range(4)),jobs,(w[port],))
            assert gap==max(map(len,before))-max(map(len,after))
            assert (gap==0)==(before==after)
            cases+=1
    # Job 0 already had a separate slot. The omitted job needs the side slot.
    recorded=certify([(0,)],(1,))
    actual=certify([(0,),(1,)],(1,))
    print(json.dumps(dict(verified=cases,recorded_gap=recorded[0],full_gap=actual[0],
                         recorded_matching=recorded[1],recorded_cover=recorded[2]),indent=2))
