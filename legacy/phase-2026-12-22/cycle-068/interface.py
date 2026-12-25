"""Run physical fit and legacy rescue for three submitted assemblies per batch."""
from itertools import product,combinations
from fractions import Fraction as F
from collections import defaultdict
import json
from pathlib import Path

jobs=(((0,1),(1,2),(0,2)),((0,1,2),(0,1,2),(0,)))
installed=(3,6,5)  # Grade bits 001,010,100.
def failures(offers,orders):
    count=0
    for route in orders:
        common=7
        for site in route:common&=offers[site]
        count+=common==0
    return count

def audit():
    readings=[]
    for offers in product((1,2),repeat=3):
        row=[failures(offers,J) for J in jobs]
        assert row[0]==row[1]
        readings.append([offers,row])
    def cuts(s):return failures([2 if i in s else 1 for i in range(3)],jobs[0])
    graph=[(i,j) for i,j in combinations(range(3),2)
           if cuts([i])+cuts([j])-cuts([i,j])>0]
    tested=0
    for offers in product(range(1,8),repeat=3):
        compatible=all(offers[i]&offers[j] for i,j in graph)
        if all(x in (1,2,4,3,6,7) for x in offers): # contiguous intervals
            assert all((failures(offers,J)==0)==compatible for J in jobs)
            tested+=1
    return dict(binary=readings,inferred_graph=graph,interval_configurations=tested,
                new_recipe=[failures(installed,J) for J in jobs])
# Qualification fixture. Three volunteered sacrificial assemblies with the actual
# routing mix. Fallback is booked BEFORE the trial to cover every possible miss.
def experiment(offers):
    loss=tuple(failures(offers,J) for J in jobs)
    # Common witness routing/observation costs 1/32. Additional active dies are
    # 1/32 each beyond one per site. Third-grade startup 1/16; capped reserve costs
    # 1/16 per booked job and 1/8 for each actual rework.
    extra=sum(max(0,o.bit_count()-1) for o in offers)
    base=F(1+extra,32)+F(any(o&4 for o in offers),16)+F(max(loss),16)
    return loss,tuple(base+F(x,8) for x in loss)
def acquire():
    cand=[]
    for offers in product(range(8),repeat=3): # includes shutdowns
        loss,cost=experiment(offers)
        if loss[0]!=loss[1]:
            cand.append((sum(cost)/2,max(cost),offers,loss,cost))
    avg,_,offers,loss,cost=min(cand)
    table={}
    for observation,J in zip(loss,jobs):
        # Derive each answer by intersecting physical grades on prospective orders.
        table[observation]=[failures(o,J) for o in product(range(1,8),repeat=3)]
    saved=dict(offers=offers,observations=loss,costs=list(map(str,cost)),mean=str(avg),
               mapping=table,offer_order='lexicographic product of masks 1..7 in site order')
    Path(__file__).with_name('method.json').write_text(json.dumps(saved,indent=2)+'\n')
    return dict(selected=offers,loss=loss,costs=list(map(str,cost)),mean=str(avg),discriminating=len(cand))
if __name__=='__main__':print(json.dumps(dict(audit=audit(),acquisition=acquire()),indent=2))
