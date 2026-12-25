"""Compile robust scientific handoff, test previously unannounced nuisance questions."""
from fractions import Fraction as F
from pathlib import Path
from itertools import product
import json

here=Path(__file__).resolve().parent
# Candidate messages learned by pairing each inadequate raw record with an adequate one.
risk=[F(1,2),F(1),F(1)]
eligible=[j for j in (1,2) if (risk[0]+risk[j])/2>=F(3,4)]
codes=[[0 if i in (0,j) else 1 for i in range(3)] for j in eligible]
(here/'renewed-child.json').write_text(json.dumps(codes))
codes=json.loads((here/'renewed-child.json').read_text())
out=[]
for c in codes:
    accuracy=[]
    for target in (1,2):
        correct=0
        for msg in (0,1):
            group=[i for i in range(3) if c[i]==msg]
            assert sum(risk[i] for i in group)/len(group)>=F(3,4)
            votes=sum(i==target for i in group)
            correct+=max(votes,len(group)-votes)
        accuracy.append(F(correct,3))
    out.append(accuracy)
mixed=[sum(col)/2 for col in zip(*out)]
assert mixed==[F(5,6)]*2
print(out,mixed)
