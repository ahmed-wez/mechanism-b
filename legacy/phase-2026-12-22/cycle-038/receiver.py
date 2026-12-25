"""Acquire a revocation-safe receiver test from measurements on public fixtures."""
from itertools import combinations, product
from pathlib import Path
from fractions import Fraction as F
import json

root=Path(__file__).resolve().parent
levels=range(1,10)
# Thresholds are simulator internals. The compiler sees only observations.
fixtures=[(1,3),(2,4),(3,6),(5,7),(7,9),(8,10)]

def pulse(receiver,orientation,level,polarity=0):
    sense,trip=receiver
    observed=orientation if level>=sense else None
    moved=level>=trip and polarity!=orientation
    return observed, orientation^moved

def commission():
    acceptable=[]
    for receiver in fixtures:
        good=[]
        for level in levels:
            trials=[pulse(receiver,b,level) for b in (0,1)]
            if trials==[(0,0),(1,1)]:good.append(level)
        acceptable.append(good)
    return acceptable

def covers(schedule,rows):
    return all(set(schedule).intersection(r) for r in rows)

def compile_tests(rows):
    if any(not r for r in rows):return None
    pending=rows[:]; selected=[]
    while pending:
        x=min(max(r) for r in pending)
        selected.append(x)
        pending=[r for r in pending if x not in r]
    assert covers(selected,rows)
    return selected

def execute(schedule,receiver,bit):
    current=bit
    for count,level in enumerate(schedule,1):
        seen,current=pulse(receiver,current,level)
        assert current==bit # a withdrawal right after this stroke must be feasible
        if seen is not None:return seen,count
    return None,len(schedule)

def main():
    rows=commission()
    schedule=compile_tests(rows)
    assert all(not covers(short,rows) for size in range(len(schedule))
               for short in combinations(levels,size))
    inherited=json.loads(json.dumps(schedule))
    traces=[execute(inherited,r,b) for r,b in product(fixtures,(0,1))]
    assert all(bit==result[0] for (_,bit),result in zip(product(fixtures,(0,1)),traces))
    # Post-commissioning receiver with no detectable displacement before tripping.
    failure=pulse((8,7),1,8)
    # Distinct task: map observed receiver orientation and upstream two-latch
    # route into the receiver's desired route. No evaluator bit in that map.
    upstream=json.loads((root.parent/'cycle-037'/'reference.json').read_text())
    import runpy
    source=runpy.run_path(str(root.parent/'cycle-037'/'reference.py'))
    env=source['env']; jobs=0
    for (w,_),row in zip(env['cases'],env['rows']):
        key=''.join(str(row[k]) for k in env['triple'])
        for perm,receiver,bit in product(source['labels'],fixtures,(0,1)):
            route,_=source['execute'](upstream['methods'][key],w,perm)
            observed,_=execute(inherited,receiver,bit)
            action=(route[0]^observed,route[1])
            assert action==(w[1]^bit,w[2])
            jobs+=1
    counts=[c for _,c in traces]
    return dict(measured_levels=rows,schedule=schedule,commissioning_trials=108,
                job_cases=jobs,mean_pulses=str(F(sum(counts),len(counts))),
                no_window_response=failure)
if __name__=='__main__':
    out=main()
    (root/'receiver.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
