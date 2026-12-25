"""Learn the backup instrument's observational equivalence classes and build a task investigator."""
from pathlib import Path
from functools import lru_cache
from itertools import permutations,product
import json,random
rng=random.Random(188)
def calibrate():
    axes=[2,0,1,2,1,0,2,1]
    circuits=[]
    for missing in axes:
        code=list(range(4));rng.shuffle(code)
        axes_kept=[j for j in range(3) if j!=missing]
        circuits.append([code[sum(((z>>k)&1)<<b for b,k in enumerate(axes_kept))] for z in range(8)])
    observed=[list(table) for table in circuits] # eight controlled, resettable standards per fixture
    classes=[sorted([list(i for i in range(8) if row[i]==v) for v in set(row)]) for row in observed]
    Path('science-packet.json').write_text(json.dumps(classes,separators=(',',':')))
    return observed

def main():
    tables=calibrate()
    classes=json.loads(Path('science-packet.json').read_text())
    def signature(q):
        return tuple(any(len({(q>>z)&1 for z in fiber})>1 for fiber in partition) for partition in classes)
    sig=[signature(q) for q in range(256)]
    # Numerical names of future queries are unavailable to the investigator. Its observations
    # are actual evaluations on chosen standards. All binary functions are initially admissible.
    @lru_cache(None)
    def fit(known,ones):
        feasible=[q for q in range(256) if q&known==ones]
        if all(sig[q]==sig[feasible[0]] for q in feasible):return 0,-1
        candidates=[]
        for z in range(8):
            bit=1<<z
            if known&bit:continue
            candidates.append((len(feasible)+fit(known|bit,ones)[0]+fit(known|bit,ones|bit)[0],z))
        return min(candidates)
    # Independent checks of the certificate: can any map from the four backup outputs
    # answer all eight standards? Full enumeration of all 16 decoder truth tables.
    for q in range(256):
        for i,tab in enumerate(tables):
            exists=any(all((decoder>>tab[z]&1)==(q>>z&1) for z in range(8)) for decoder in range(16))
            assert exists!=sig[q][i]
    def trial(q,order=None):
        known=ones=0;trace=[]
        while fit(known,ones)[1]>=0:
            z=fit(known,ones)[1] if order is None else order[len(trace)]
            known|=1<<z;ones|=q&(1<<z);trace.append(z)
        return trace
    traces=[trial(q) for q in range(256)]
    # Compute total cost for every nonadaptive order with adaptive stopping using prefix costs.
    @lru_cache(None)
    def unresolved(mask):
        return sum(1 for q in range(256) if fit(mask,q&mask)[1]>=0)
    fixed=min((sum(unresolved(sum(1<<z for z in order[:k])) for k in range(8)),order) for order in permutations(range(8)))
    assert sum(map(len,traces))==fit(0,0)[0]
    out=dict(tables=tables,signatures=sig,traces=traces,adaptive=sum(map(len,traces)),best_fixed=fixed,
             full_support=sum(all(v) for v in sig),packet_bytes=Path('science-packet.json').stat().st_size)
    print(out['adaptive'],fixed,out['full_support'],out['packet_bytes'])
    Path('learning.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
if __name__=='__main__':main()
