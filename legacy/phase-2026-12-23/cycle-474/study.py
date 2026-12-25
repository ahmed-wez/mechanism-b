"""Commission response families, then compile safe investigations on lossy records."""
from fractions import Fraction
from functools import cache
from itertools import product
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
CAP = 3  # all physical numbers below are represented by decimal log exponents
SCALES = (-3, 6)
SETPOINTS = (-5,-4,-3,-2,0,2,4,6,7)
# Hardware response, deliberately isolated from model predictions.
def observe(world, current):
    initial_v, initial_i, mode = world
    ratio = Fraction(10)**(current-initial_i)
    gain = (1/ratio, Fraction(1), ratio)[mode]
    return Fraction(10)**initial_v * gain

def calibrate():
    # Two exact reference readings per type. Infer a log slope via adjacent decades.
    result=[]
    for mode in range(3):
        voltages=[observe((0,0,mode),x) for x in (0,1)]
        result.append(next(s for s in range(-4,5) if Fraction(10)**s==voltages[1]/voltages[0]))
    return result

def signature(state, x):
    voltage,current,slope=state
    return voltage+slope*(x-current)

def synthesize(states, goal, cap):
    # goal(h) specifies what a correct reusable packet or task decision must identify.
    @cache
    def solve(group):
        labels={goal(h) for h in group}
        if len(labels)==1:
            return 0,('answer',next(iter(labels)))
        best=None
        for x in SETPOINTS:
            levels={signature(h,x) for h in group}
            if max(levels)+x>cap:continue
            for threshold in sorted(levels)[:-1]:
                lo=tuple(h for h in group if signature(h,x)<=threshold)
                hi=tuple(h for h in group if signature(h,x)>threshold)
                left,right=solve(lo),solve(hi)
                if left is None or right is None:continue
                score=len(group)+left[0]+right[0]
                if best is None or score<best[0]:
                    best=score,('probe',x,threshold,left[1],right[1])
        return best
    return solve(tuple(states))

def evaluate():
    slopes=calibrate()
    packet=HERE/'inheritance.json'
    packet.write_text(json.dumps(dict(slopes=slopes,cap=CAP)))
    model=json.loads(packet.read_text())
    counts=dict(trials=0,safe_requests=0,archive_services=0,archive_missed=0,
                targeted_reads=0,reusable_reads=0,raw_targeted_reads=0,raw_reusable_reads=0,
                true_services=0,copy_services=0,copy_violations=0,diagnostic_violations=0)
    archive_ambiguous=0
    def replay(plan,world):
        steps=0
        while plan[0]=='probe':
            _,x,c,lo,hi=plan
            voltage=observe(world,x)
            counts['diagnostic_violations']+=voltage*Fraction(10)**x>Fraction(10)**CAP
            plan=hi if voltage>Fraction(10)**c else lo
            steps+=1
        return plan[1],steps
    for vo,io in ((0,0),(1,-1),(-1,1)):
        # Only previously admissible records are handed over. Offsets are retained.
        for old_power in sorted({v+i+vo+io for v,i in product(SCALES,repeat=2)}):
            if old_power>CAP:continue
            states=[(v+vo,i+io,s) for v,i,s in product(SCALES,SCALES,model['slopes']) if v+i+vo+io==old_power]
            def response(h):
                return tuple(signature(h,x) for x in SETPOINTS)
            for x in SETPOINTS:
                def target(h):
                    return signature(h,x)+x<=model['cap']
                archive_all=all(map(target,states))
                archive_ambiguous+=len(set(map(target,states)))>1
                for h in states:
                    world=h[:2]+(slopes.index(h[2]),)
                    truth=observe(world,x)*Fraction(10)**x<=Fraction(10)**CAP
                    counts['trials']+=1
                    counts['safe_requests']+=truth
                    counts['archive_services']+=archive_all
                    counts['archive_missed']+=truth and not archive_all
                    for source,group in [('',states),('raw_', [q for q in states if q[:2]==h[:2]])]:
                        for name,goal in [('targeted',target),('reusable',response)]:
                            plan=synthesize(group,goal,model['cap'])
                            assert plan is not None
                            answer,reads=replay(plan[1],world)
                            counts[source+name+'_reads']+=reads
                            if name=='reusable':
                                actual=tuple(observe(world,t) for t in SETPOINTS)
                                assert tuple(Fraction(10)**y for y in answer)==actual
                            else:assert answer==truth
                            if not source and name=='targeted':
                                counts['true_services']+=answer
                                # Identical investigation; private switch accepts all.
                                counts['copy_services']+=1
                                counts['copy_violations']+=not truth
    return dict(counts=counts,ambiguous_archive_contexts=archive_ambiguous,
                archive_contexts=3*2*len(SETPOINTS),calibration_readings=6)
if __name__=='__main__':
    print(json.dumps(evaluate(),indent=2))
