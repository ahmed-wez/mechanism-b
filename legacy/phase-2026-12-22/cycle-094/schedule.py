"""Local scientific scheduling benchmark: exact optimality witness vs direct reassignment."""
import json
from statistics import median
from time import perf_counter_ns
import numpy as np
from scipy.optimize import linear_sum_assignment

def schedule(cost):
    _, slots = linear_sum_assignment(cost)
    return slots

def certify(cost,slots):
    # Dual potentials v[j] <= v[slot(i)] + c[i,j]-c[i,slot(i)].
    n=len(slots)
    chosen=cost[np.arange(n),slots]
    delta=cost-chosen[:,None]
    v=np.zeros(n,dtype=np.int64)
    for _ in range(n):
        updated=np.minimum(v,(v[slots,None]+delta).min(axis=0))
        if np.array_equal(v,updated): break
        v=updated
    return chosen-v[slots],v

def verify(cost,packet):
    # Bound dimensions and integers before arithmetic, including on malformed input.
    n=len(cost)
    if type(packet) is not list or len(packet)!=3: return False
    if any(type(a) is not list or len(a)!=n or
           any(type(z) is not int or abs(z)>10**8 for z in a) for a in packet): return False
    slots,u,v=map(np.array,packet)
    if not np.array_equal(np.sort(slots),np.arange(n)): return False
    return bool(np.all(u[:,None]+v<=cost) and np.all(u+v[slots]==cost[np.arange(n),slots]))

def benchmark():
    rows=[]
    for n in (32,128,512):
        direct=[]; witness=[]; check=[]; wire=[]; failures=0
        for seed in range(9):
            rng=np.random.default_rng(seed)
            cost=rng.integers(1,10000,(n,n))
            t=perf_counter_ns();slots=schedule(cost);direct.append(perf_counter_ns()-t)
            t=perf_counter_ns();u,v=certify(cost,slots)
            data=json.dumps([slots.tolist(),u.tolist(),v.tolist()],separators=(',',':'))
            witness.append(perf_counter_ns()-t);wire.append(len(data))
            t=perf_counter_ns();assert verify(cost,json.loads(data));check.append(perf_counter_ns()-t)
            bad=json.loads(data);bad[1][0]+=1
            assert not verify(cost,bad)
            # A stale packet may be correct in another instance. Check this explicitly.
            assert not verify(cost+1,json.loads(data))
            failures+=2
        rows.append(dict(n=n,instances=len(direct),invalid_packets_rejected=failures,
                         direct_us=round(median(direct)/1000,1),
                         extra_witness_and_encode_us=round(median(witness)/1000,1),
                         decode_verify_us=round(median(check)/1000,1),median_bytes=median(wire)))
    return rows
if __name__=='__main__': print(json.dumps(benchmark(),indent=2))
