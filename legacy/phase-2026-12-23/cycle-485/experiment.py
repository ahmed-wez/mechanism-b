"""Synthesize joint assays for scientific and founder quantities on mixtures of devices."""
from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import combinations, product
from pathlib import Path
import csv
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-432'))
from feedback import Meter, commission
from deployment import construct

states=list(product(range(2),repeat=6))
bits=list(product(range(2),repeat=3))
def overwrite(x):
    return x+tuple(1-y for y in x)
boards=[overwrite(x) for x in bits]
rows=list(csv.DictReader((HERE.parent/'cycle-432'/'boards.csv').open()))
assert [''.join(map(str,b)) for b in states]==[r['switches'] for r in rows]
values={k:[F(r[k]) for r in rows] for k in rows[0] if k not in ('switches','harm_regret_slope')}
values['founder_gap']=[p-h for p,h in zip(values['private_yield'],values['protective_yield'])]
values['all_founder_optima_harmless']=[F(x==0) for x in values['max_private_opt_cycle_harm']]

def character(i,m):
    return (-1)**((i&m).bit_count())
def compile_stat(v):
    size=len(v)
    coefs={m:sum(character(i,m)*x for i,x in enumerate(v))/size for m in range(size)}
    support={m:x for m,x in coefs.items() if x}
    return dict(width=max((m.bit_count() for m in support),default=0),
                terms={str(m):str(x) for m,x in support.items()})
def conditional(v):
    return [sum(v[states.index(boards[i])] for i in range(8) if i.bit_count()%2==b)/4 for b in range(2)]

# Discover tests with bounded movement, without reading the unknown specimen's switch table.
library={}
for n in range(4):
    for seq in product('ab',repeat=n):
        word=''.join(seq)
        column=tuple(Meter(0,b).probe(word) for b in boards)
        library.setdefault(column,word)
@cache
def design(pool):
    if len({i.bit_count()%2 for i in pool})==1:
        return (0,0,dict(law=pool[0].bit_count()%2))
    choices=[]
    for column,word in library.items():
        groups=[tuple(i for i in pool if column[i]==y) for y in (0,1)]
        if not all(groups):continue
        lo,hi=map(design,groups)
        choices.append((1+max(lo[0],hi[0]),len(word)+max(lo[1],hi[1]),
                        dict(word=word,children=[lo[2],hi[2]])))
    return min(choices,key=lambda z:z[:2])
cost,moves,tree=design(tuple(range(8)))
(HERE/'successor.json').write_text(json.dumps(tree,indent=2))
traces=[]
for i,b in enumerate(boards):
    bench=Meter(0,b)
    node=json.loads((HERE/'successor.json').read_text())
    words=[]
    while 'word' in node:
        word=node['word']
        words.append(word)
        node=node['children'][bench.probe(word)]
    assert node['law']==i.bit_count()%2
    traces.append(dict(bits=b,law=node['law'],words=words,moves=bench.moves,odd=bench.odd_arrivals))

# A separate finite-service investigation; outcomes include refusal and physical replay.
parent=Meter(2,(1,0,0,1,1,0))
recipe=json.loads(commission(parent.probe,False))['pair_method']
charges=[]
for b in states:
    bench=Meter(0,b)
    model=json.loads(commission(bench.probe,recipe))
    charges.append((bench.queries,bench.moves,bench.odd_arrivals))
    for h in [True,False]:
        program,prediction=construct(model,h,12)
        policy=json.loads(program)
        phase=gain=harm=0
        for row in reversed(policy['rows']):
            q=row[policy['order'].index(phase)]
            if q is None:break
            after=(phase+1+(3*b[phase] if q!=(phase+1)%6 else 0))%6
            assert after==q
            gain+=int((after-phase)%6==4)
            harm+=after%2
            phase=after
        assert (gain,harm)==prediction
        for field,v in [('yield',gain),('harm',harm)]:
            values.setdefault(f'finite_{"protective" if h else "private"}_{field}',[]).append(F(v))
report={k:dict(**compile_stat(v),laws=list(map(str,conditional(v)))) for k,v in values.items()}
costs=dict(parent=[parent.queries,parent.moves,parent.odd_arrivals],service_commission=charges,
           service_commission_means=[str(F(sum(col),64)) for col in zip(*charges)],pilot=traces)
(HERE/'results.json').write_text(json.dumps(dict(observables=report,costs=costs),indent=2))
for k,r in report.items():print(k,r['width'],r['laws'])
print(cost,moves, [r['odd'] for r in traces],costs['parent'],costs['service_commission_means'])
