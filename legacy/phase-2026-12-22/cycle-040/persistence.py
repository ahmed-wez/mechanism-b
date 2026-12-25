"""Check a persistent clearance witness and compare one and repeated deviations."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json

root=Path(__file__).resolve().parent
prior=json.loads((root.parent/'cycle-038'/'receiver.json').read_text())
parts=[(min(r), max(r)+1) for r in prior['measured_levels']]+[(8,7)]

def inspect(stream, parallel=False):
    # A differential follower sees both working faces of each receiver on this line.
    # Its drag pointer holds the least separation until the buyer reads it.
    held=None
    for (s,d),on_side in stream:
        if parallel and on_side:continue
        gap=d-s
        held=gap if held is None else min(held,gap)
    return held is not None and held<1

def first_audit_transform(ps,delta):
    # Backward-one-period recursion closed around a deterministic public cycle.
    result=[]
    for t in range(len(ps)):
        total=F(0);survive=F(1)
        for j in range(len(ps)):
            p=ps[(t+j)%len(ps)]
            total+=survive*p
            survive*=delta*(1-p)
        result.append(total/(1-survive))
    return result

def run():
    count=0
    for batch in product(parts,repeat=4):
        assert inspect([(part,False) for part in batch])==any(s>=d for s,d in batch)
        count+=1
    assert not inspect([(parts[0],False),(parts[-1],True)],parallel=True)
    assert min(d for s,d in parts[:-1])-max(s for s,d in parts[:-1])<1
    delta=F(9,10);v=4;g=1;b=F(v)/(1-delta)
    isolated=F(g)*(1-delta)/(b-delta*g)
    persistent=g/b
    threshold=F(g)/(v+delta*g)
    opts=(F(0),isolated,F(1,100),persistent,F(1,20),F(1))
    schedules=feasible=0;lowest=1
    for length in range(1,5):
        for ps in product(opts,repeat=length):
            schedules+=1
            a=first_audit_transform(ps,delta)
            # Independent check: always shortcut until cancellation. Solve
            # its value recursion without using the hitting-time expression.
            for start in range(length):
                cash=F(0);s=F(1)
                for j in range(length):
                    p=ps[(start+j)%length]
                    cash+=s*(g+(1-p)*v)
                    s*=delta*(1-p)
                dirty=cash/(1-s)
                assert (dirty<=b)==(a[start]>=threshold)
            if min(a)>=threshold:
                feasible+=1
                rate=sum(ps)/length
                lowest=min(lowest,rate)
                assert rate>=persistent
    trial=F(1,100);a=first_audit_transform([trial],delta)[0]
    out=dict(witness_checks=count,periodic_schedules=schedules,feasible=feasible,
             least_mean=str(lowest),isolated_break_even=str(isolated),
             repeat_break_even=str(persistent),at_one_percent_single_gain=str(g-b*a),
             at_one_percent_repeat_gain=str((g+(1-trial)*v)/(1-delta*(1-trial))-b),
             bypass_cost_break_even=str(F(1,2)/(1-delta)))
    return out
if __name__=='__main__':
    out=run()
    (root/'persistence.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
