"""Independent unrestricted topological search, on tuples of bit values."""
import itertools
import json
from pathlib import Path
from functools import cache

here=Path(__file__).resolve().parent
rows=list(itertools.product((0,1),repeat=3))
def bits(t):
    return tuple((t>>i)&1 for i in range(8))
start=frozenset(tuple(row[i] for row in rows) for i in range(3)) | {bits(0),bits(255)}
goal=frozenset([tuple(x^y for x,y,_ in rows),tuple(x*y for x,y,_ in rows)])
@cache
def options(a,b):
    return {tuple(truth[2*x+y] for x,y in zip(a,b)) for truth in itertools.product((0,1),repeat=4)}
layer={start}
for depth in (1,2,3):
    following=set()
    for wires in layer:
        for a,b in itertools.combinations_with_replacement(wires,2):
            for output in options(a,b)-wires:
                new=wires|{output}
                if len(goal-new)<=3-depth:
                    following.add(new)
    layer=following
    if depth>=2:
        possible=set().union(*(w for w in layer if goal<=w))
        assert len(possible)=={2:7,3:58}[depth]
        assert bits(254) not in possible
        if depth==3:assert bits(128) in possible
for record in json.loads((here/'recoding.json').read_text()):
    for x,y,_ in rows:
        word=record['code'][x+y]
        assert record['code'].index(word)==x+y
# Verify deployable canonical human/private circuits by evaluating gates on individual bits.
r=json.loads((here/'results.json').read_text())
for policy in ('human','private'):
    for i,row in enumerate(rows):
        wires=dict(zip(r['inputs'],row))
        wires.update({0:0,255:1})
        for x,y,lut,out in r[policy]['circuit']:
            wires[out]=lut>>(2*wires[x]+wires[y])&1
        assert wires[r[policy]['table']]==bits(r[policy]['table'])[i]
        assert [wires[t] for t in r['science']]==[(row[0]+row[1])%2,row[0]*row[1]]
print('Passed canonical exhaustive resynthesis, circuit replay, and 24 encoding round trips.')
