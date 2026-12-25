"""Search for a sound test of otherwise expiring work capacity on a finite fixture."""
from itertools import permutations
from pathlib import Path
import json


def run(plan,cap,initial,inbound,retire,units,late=0):
    free=cap-initial
    held=missed=0
    closed=False
    answer=False
    def arrive(count):
        nonlocal free,missed
        used=min(count,free)
        free-=used
        missed+=count-used
    for op in plan:
        if op=='wait':
            arrive(inbound)
            closed=True
        elif op=='inspect':
            answer=free>=units
        elif op=='reserve':
            answer=free>=units
            if answer:
                held=units
                free-=units
    if not closed:
        arrive(inbound)
    # A fresh demand after the stated closure challenges the family assumption.
    arrive(late)
    if retire:
        free=0
    exposure=max(0,units-held-free) if answer else 0
    return answer,missed,exposure


def audit(plan,caps,units):
    count=accepted=wrong=lost=0
    for cap in caps:
        for initial in range(cap+1):
            for inbound in range(cap-initial+1):
                for retire in (0,1):
                    count+=1
                    yes,miss,side=run(plan,cap,initial,inbound,retire,units)
                    accepted+=yes
                    wrong+=int(bool(yes and side) or bool(miss))
                    lost+=int(not yes and cap-initial-inbound>=units)
    return dict(cases=count,accepted=accepted,violations=wrong,missed_capacity=lost)


if __name__=='__main__':
    actions=('wait','inspect','reserve')
    rows=[]
    for n in range(1,4):
        for plan in permutations(actions,n):
            result=audit(plan,(2,3),1)
            rows.append((result['violations'],result['missed_capacity'],len(plan),plan))
    selected=min(rows)[-1]
    path=Path(__file__).with_name('capacity-method.json')
    path.write_text(json.dumps(dict(operations=selected,procedures=len(rows)),indent=2)+'\n')
    compiled=json.loads(path.read_text())['operations']
    transfer=audit(compiled,(4,5,6),2)
    assert transfer['violations']==transfer['missed_capacity']==0
    late=run(compiled,4,2,0,False,2,late=1)
    assert late==(True,1,0)
    print(json.dumps(dict(training=audit(selected,(2,3),1),transfer=transfer,
                          inspection_alone=audit(('inspect',),(4,5,6),2),
                          early_reservation=audit(('reserve',),(4,5,6),2),
                          post_closure_arrival=late),indent=2))
