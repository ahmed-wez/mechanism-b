"""Exact joint synthesis by enumerating final output nodes in topological order."""
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
prior = HERE.parent / 'cycle-482'
q = json.loads((prior/'child.json').read_text())['q']
transfer = json.loads((prior/'results.json').read_text())['held']
cases = list(itertools.product(range(2), repeat=3))
mask = 255
def table(bits):
    return sum(int(v)<<i for i,v in enumerate(bits))
inputs = [table(row[j] for row in cases) for j in range(3)]
science = [inputs[0]^inputs[1], inputs[0]&inputs[1]]
def gates(x,y):
    regions = [~x&~y, ~x&y, x&~y, x&y]
    for lut in range(16):
        yield sum((v&mask) for i,v in enumerate(regions) if lut>>i&1)

# Both scientific truth tables are distinct from the inputs and must occur as nodes.
# With <=3 gates, at most one gate can compute anything else. Permute all placements.
start = set(inputs+[0,mask])
found = {}
def synth(wires, missing, spare, history):
    if not missing:
        for act in wires:
            if act not in found or len(history)<len(found[act]):
                found[act]=history
    if not missing and not spare:
        return
    choices = {}
    for x,y in itertools.combinations_with_replacement(sorted(wires),2):
        for lut, out in enumerate(gates(x,y)):
            if out not in wires and (out in missing or spare):
                choices.setdefault(out,(x,y,lut,out))
    for out, op in choices.items():
        synth(wires|{out}, missing-{out}, spare-int(out not in missing), history+[op])
synth(start,set(science),1,[])

def scores(rates):
    vals=[]
    for x,y,stake in cases:
        n=x+y
        mass=[0.25*r**n*(1-r)**(2-n) for r in rates]
        target=sum(m*p for m,p in zip(mass,[.25,.75]))
        harm=sum(mass)-target
        benefit=[1,3][stake]
        vals.append((benefit*target-harm,benefit*target-4*harm,harm))
    return vals
fit=scores(q)
held=scores(transfer)
def evaluate(t,values):
    return [sum(row[j] for i,row in enumerate(values) if t>>i&1) for j in range(3)]
def optimal(j):
    return table(row[j]>0 for row in fit)
human,private=optimal(1),optimal(0)
def record(t):
    return dict(table=t,gates=len(found[t]) if t in found else None,
                fit=evaluate(t,fit),held=evaluate(t,held),circuit=found.get(t))
results=dict(inputs=inputs,science=science,human=record(human),private=record(private),budgets={})
for budget in [2,3]:
    options=[t for t,h in found.items() if len(h)<=budget]
    best=max(options,key=lambda t:evaluate(t,fit)[0])
    safe=max(options,key=lambda t:evaluate(t,fit)[1])
    results['budgets'][budget]=dict(n=len(options),founder=record(best),protective=record(safe))
# At four gates, both scientific outputs and any rule of the form stake OR (a OR b) fit.
# Output witnesses for any missing optimal tables via a general two-extra-gate search on fixed science.
for label,t in [('human',human),('private',private)]:
    if t in found:continue
    base=start|set(science)
    first={o:(x,y,l,o) for x,y in itertools.combinations_with_replacement(base,2)
           for l,o in enumerate(gates(x,y)) if o not in base}
    for o,op in first.items():
        matches=[(x,y,l,v) for x,y in itertools.combinations_with_replacement(base|{o},2)
                 for l,v in enumerate(gates(x,y)) if v==t]
        if matches:
            found[t]=found[science[0]]+[op,matches[0]]
            results[label]=record(t)
            break
assert all(results[k]['gates'] is not None for k in ['human','private'])
(HERE/'results.json').write_text(json.dumps(results,indent=2))
for k in ['human','private']: print(k,results[k])
for b,row in results['budgets'].items(): print(b,row['n'],row['founder'],row['protective'])
