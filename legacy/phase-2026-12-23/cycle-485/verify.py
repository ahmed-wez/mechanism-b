"""Close the entire physical word automaton and evaluate every two-read transcript."""
from collections import deque
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import csv
import json

here=Path(__file__).resolve().parent
small=list(product((0,1),repeat=3))
boards=[x+tuple(1-y for y in x) for x in small]
start=(0,)*8
seen={start}
q=deque([start])
columns=set()
while q:
    row=q.popleft()
    columns.add(tuple(int(z==0) for z in row))
    for use_b in [0,1]:
        after=tuple((z+1+3*use_b*b[z])%6 for z,b in zip(row,boards))
        if after not in seen:
            q.append(after)
            seen.add(after)
parity=[sum(x)%2 for x in small]
for a,b in product(columns,repeat=2):
    for x,y in product(range(2),repeat=2):
        counts=[sum(p==j and u==x and v==y for p,u,v in zip(parity,a,b)) for j in range(2)]
        assert counts[0]==counts[1]
# Independently recover the interaction order via mixed finite differences.
r=json.loads((here/'results.json').read_text())['observables']
rows=list(csv.DictReader((here.parent/'cycle-432'/'boards.csv').open()))
for name in ['private_yield','protective_yield','min_private_opt_cycle_harm','max_private_opt_cycle_harm','all_founder_optima_harmless','founder_gap','protective_harm']:
    def get(row):
        if name=='founder_gap':return F(row['private_yield'])-F(row['protective_yield'])
        if name=='all_founder_optima_harmless':return F(F(row['max_private_opt_cycle_harm'])==0)
        return F(row[name])
    arr=list(map(get,rows))
    for j in range(6):
        for i in range(64):
            if i>>j&1: arr[i]-=arr[i^(1<<j)]
    assert max(i.bit_count() for i,v in enumerate(arr) if v)==r[name]['width']
print('Reachable joint phase vectors:',len(seen),'possible word-output columns:',len(columns))
print('All two-report leaves coincide in law. Seven interaction orders independently verified.')
