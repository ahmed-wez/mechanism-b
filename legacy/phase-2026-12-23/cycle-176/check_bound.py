"""Check attainability of the cross-design bound at publicly observed fresh cues."""
from itertools import permutations,product
from fractions import Fraction as F
import json
from pathlib import Path
rows=[]
for cues in product((0,1),repeat=3):
    joint=[F(sum((cues[j],cues[h])==(p,b) for j,h in permutations(range(3),2)),6)
           for p,b in product((0,1),repeat=2)]
    a,b,c,d=joint
    h0=max(a+c,b+d);loss=max(F(0),h0-a-d)
    rows.append((h0,1-loss))
score=tuple(sum(pair[i] for pair in rows)/8 for i in (0,1))
assert score==(F(3,4),F(3,4))
r=json.loads(Path('results.json').read_text())
floor=F(r['beneficiary']['no_report_h'])
outside=F(r['private']['private_no_report'])
required=floor+outside-F(3,2)
assert required==F(13,64)
# If availability differs iid and a missed service has zero payoff:
# p_H * (83/128) > p_P * (109/128).
print('No-parent, no-child assay sharp pair',score,'repair mass',required,'share of conflicts',2*required)
print('Required availability ratio',outside/F(r['beneficiary']['oracle_private']))
