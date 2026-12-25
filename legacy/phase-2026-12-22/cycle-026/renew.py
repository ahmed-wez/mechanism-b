"""Plan a new workshop application using only evidence permitted for that use."""
from itertools import product
from functools import lru_cache
from fractions import Fraction as F
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
# A standardized part has an individual offset as well as a machine orientation.
# The old worker's material is never used for the new volunteer's calibration.
worlds=list(product(range(2),repeat=3)) # orientation, old offset, new offset
def operate(w,probe):
    machine,old,new=w
    if probe=='standard':
        # A fixture with zero individual offset, from independent stock.
        return machine
    if probe=='replacement':
        return new
    if probe=='old record':
        return machine^old
    raise KeyError(probe)

def deploy(w,application,setting):
    machine,old,new=w
    bias={'shared machine':0,'replacement part':new,'original part':old}[application]
    return 1+4*(setting!=(machine^bias))

def plan(calibration,probes):
    @lru_cache(None)
    def opt(states):
        valid=[s for s in (0,1) if all(calibration[i]["hours"][s]==1 for i in states)]
        if valid:return (0,dict(route=valid[0]))
        best=(float('inf'),None)
        for probe,cost in probes:
            groups=[tuple(i for i in states if calibration[i]["read"][probe]==y) for y in (0,1)]
            if not all(groups):continue
            branches=[opt(g) for g in groups]
            value=cost+max(v for v,_ in branches)
            if value<best[0]:best=(value,dict(probe=probe,branches=[t for _,t in branches]))
        return best
    return opt(tuple(range(len(worlds))))

def execute(tree,world):
    while 'probe' in tree:
        tree=tree['branches'][operate(world,tree['probe'])]
    return tree['route']

def bench_operation(seq):
    # A coupling can be made before or after the load is switched to a new
    # part lot. Wrong assembly order leaves the workshop unable to deliver.
    attached = False
    part = 'shared machine'
    for step in seq:
        if step=='fit collar':
            attached=True
        elif step=='exchange lot':
            part='replacement part' if attached else 'original part'
        elif step=='press':
            return part if attached else None
    return None

def investigate():
    # Names of production classes are evaluator annotations. The investigator
    # identifies useful recipes by observing bench delivery and measured labor.
    found={}; spent=0; tried=0
    for length in range(1,5):
        for prefix in product(('fit collar','exchange lot'),repeat=length-1):
            seq=prefix+('press',)
            tried+=1
            spent+=len(seq)+1 # assembly, press, restore
            app=bench_operation(seq)
            if app is None:continue
            rows=[]
            for w in worlds:
                reads={p:operate(w,p) for p in ('standard','replacement','old record')}
                hours=[deploy(w,app,r) for r in (0,1)]
                spent+=sum(hours)+len(reads)
                rows.append(dict(read=reads,hours=hours))
            signature=tuple(tuple(row['hours']) for row in rows)
            found.setdefault(signature,dict(recipe=seq,calibration=rows,annotation=app))
    return list(found.values()),dict(tried=tried,bench_cost=spent)

if __name__=='__main__':
    discovered,account=investigate();results={};contexts={}
    independent=(('standard',2),('replacement',1))
    for item in discovered:
        app=item['annotation']
        contexts[app]=item['recipe']
        rows={}
        for tag,ops in [('refused',independent),('renewed',independent+(('old record',1),))]:
            cost,tree=plan(item["calibration"],ops)
            if tree:
                transferred=json.loads(json.dumps(tree))
                assert all(deploy(w,app,execute(transferred,w))==1 for w in worlds)
            rows[tag]=dict(worst_cost=cost if tree else None,tree=tree)
        results[app]=rows
    assert results['original part']['refused']['tree'] is None
    assert results['replacement part']['refused']['worst_cost']==3
    out=dict(discovered_recipes=contexts,commissioning=account,results=results)
    (ROOT/'renew.json').write_text(json.dumps(out,indent=2))
    print(results)
