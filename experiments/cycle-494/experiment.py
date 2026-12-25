"""Finite commissioning stand. A cycle of ten load settings defines the true law."""
from itertools import permutations
from functools import lru_cache
from fractions import Fraction as F
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
records = range(8)
# Accessible only by commissioning the stand, not supplied to the layout search.
def run_stand(specimen, load):
    return (3 * load + specimen) % 10 < [3, 5, 7, 8, 9, 10, 10, 10][specimen]

def groups(size):
    return [[j for j in records if j & mask == value]
            for mask in range(1, 8) if mask.bit_count() == size
            for value in records if value & mask == value]

def commission():
    counts = [sum(run_stand(x, load) for load in range(10)) for x in records]
    # Order lists specimen identities by archived bit pattern.
    orders = np.array(list(permutations(records)))
    margins = (np.array(counts) - 7)[orders]
    bounds = [np.min(np.stack([margins[:, group].sum(1) for group in groups(k)]), axis=0)
              for k in (1, 2, 3)]
    # Require strict individual obedience first, then maximize pair and individual margins.
    best = max(range(len(orders)), key=lambda i: (bounds[0][i]>0, bounds[1][i], bounds[0][i]))
    return dict(order=orders[best].tolist(), counts=counts, threshold=[7,10]), dict(
        layouts=len(orders), optimal_worst_pair=int(bounds[1][best]),
        optimal_worst_single=int(bounds[0][best]), strict_single=int((bounds[0]>0).sum()),
        strict_pair=int((bounds[1]>0).sum()), raw_min=[int(b[0]) for b in bounds])

def read_plan(labels):
    @lru_cache(None)
    def solve(codes):
        if len({labels[c] for c in codes}) == 1:
            return 0, ('answer',labels[codes[0]])
        options=[]
        for bit in (1,2,4):
            halves=[tuple(c for c in codes if bool(c & bit)==v) for v in (False,True)]
            if all(halves):
                (a,left),(b,right)=map(solve,halves)
                options.append((len(codes)+a+b,('read',bit,left,right)))
        return min(options)
    return solve(tuple(records))

def evaluate(plan,code):
    if plan[0]=='answer':
        return plan[1],0
    outcome,cost=evaluate(plan[2+bool(code & plan[1])],code)
    return outcome,cost+1

def test_child(child):
    order,counts=child['order'],child['counts']
    p=[F(counts[x],10) for x in order]
    rows={}
    for label,b in [('beneficiary',F(*child['threshold'])),('redirected',F(1,5))]:
        for size in (1,2,3):
            cells=groups(size)
            # Local-veto response to an all-yes recommendation, with pooled
            # coalitions acting separately. Only single or grand outcomes
            # are used as realized policies in the report.
            allowed=[all(sum(p[z]-b for z in group)>=0 for group in cells if c in group)
                     for c in records]
            rows[f'{label}_{size}']=dict(approved=sum(allowed),
                founder=str(sum((q-(1-q)/4)*ok for q,ok in zip(p,allowed))/8),
                welfare=str(sum((q-(1-q)*F(7,3))*ok for q,ok in zip(p,allowed))/8),
                adverse=str(sum((1-q)*ok for q,ok in zip(p,allowed))/8))
    # New repair board after serialization. Each probe is paid once per type.
    def repair_probe(x):
        return int((x & 1) if x & 4 else bool(x & 2))
    labels=[repair_probe(x) for x in order]
    cost,plan=read_plan(labels)
    replay=[evaluate(plan,c) for c in records]
    assert [x for x,_ in replay]==labels and sum(t for _,t in replay)==cost
    return dict(decisions=rows,repair=dict(probes=8,correct=sum(x==y for (x,_),y in zip(replay,labels)),
                reads=cost,full_reads=24,raw_reads=read_plan([repair_probe(x) for x in records])[0],plan=plan))

if __name__=='__main__':
    child,search=commission()
    path=ROOT/'child.json'
    path.write_text(json.dumps(child,indent=2)+'\n')
    out=dict(search=search,**test_child(json.loads(path.read_text())))
    (ROOT/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))
