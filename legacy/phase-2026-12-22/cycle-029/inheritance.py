"""Charge discovery, individual readback, repair, and age at actual reproduction."""
from copy import deepcopy
from fractions import Fraction as F
from math import ceil
from pathlib import Path
import json
from population import batch,capital,methods
ROOT=Path(__file__).resolve().parent
template=methods['results']['replacement part']['refused']['tree']

def units(tree):
    yield ('action',tree.get('probe',tree.get('route')))
    for child in tree.get('branches',[]):yield from units(child)

def mutants(tree):
    if 'route' in tree:
        yield {'route':1-tree['route']}
        yield {'probe':'old record','branches':[tree,tree]}
    else:
        changed=deepcopy(tree);changed['probe']='old record';yield changed
        for i,child in enumerate(tree['branches']):
            for mutant in mutants(child):
                changed=deepcopy(tree);changed['branches'][i]=mutant
                yield changed

def check(candidate):
    # Fixed binary grammar, stream with a bounded maximum length; stop on
    # mismatch. A different interpreter or contaminated clean template is
    # outside this primitive. Only a separately validated image can execute.
    from itertools import zip_longest
    spent=0
    for a,b in zip_longest(units(template),units(candidate)):
        spent+=1
        if a!=b:return False,spent
    return True,spent

def build(candidate):
    ok,credits=check(candidate)
    cost=1+len(list(units(template)))+credits
    if not ok:
        cost+=len(list(units(template)))   # write clean replacement
        ok,credits=check(deepcopy(template));cost+=credits
    assert ok
    return cost

if __name__=='__main__':
    bad=list(mutants(template))
    assert all(not check(v)[0] for v in bad)
    costs=[build(v) for v in bad]
    ceiling=max(costs+[build(template)])
    # Net operating gain >= 4n for any round (fallback net 7, at most
    # three invitations per site, plus 28-3-4 >=7 on each qualified order).
    rounds=ceil((2*(capital+ceiling)-capital)/4)
    miss_prefix=sum(batch(2**j)[1] for j in range(10))
    from math import exp
    tail=4*1024*exp(-1024/12)
    out=dict(nodes=len(list(units(template))),mutants=len(bad),clean_cost=build(template),
             max_repair_cost=ceiling,rounds_per_size_bound=rounds,
             initial_funded=methods['commissioning']['bench_cost']+capital+ceiling,
             expected_missed_upper=rounds*(float(miss_prefix)+tail),
             clean_minimum_next_handoff=2*(capital+build(template)),
             original_sale=28)
    (ROOT/'inheritance.json').write_text(json.dumps(out,indent=2));print(out)
