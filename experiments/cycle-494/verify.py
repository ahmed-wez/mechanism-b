"""Independent checks from terminal payoffs and cube edges, without importing the search."""
import json
from pathlib import Path
from itertools import permutations
from fractions import Fraction as F

root=Path(__file__).resolve().parent
child=json.loads((root/'child.json').read_text())
saved=json.loads((root/'results.json').read_text())
p=child['counts']
def check(order):
    margins=[p[x]-7 for x in order]
    faces=[sum(m for c,m in enumerate(margins) if (c & bit)==val)
           for bit in (1,2,4) for val in (0,bit)]
    edges=[m+margins[c^bit] for c,m in enumerate(margins) for bit in (1,2,4)]
    return min(faces),min(edges)

scores=[check(o) for o in permutations(range(8))]
strict=[(edge,face) for face,edge in scores if face>0]
assert len(strict)==2304 and max(strict)==(-2,2)
assert check(child['order'])==(2,-2)
assert max(e for _,e in scores)==-1
for name,accepted in [('beneficiary_1',range(8)),('beneficiary_3',range(2,8)),('redirected_3',range(8))]:
    positive=sum(p[x] for x in accepted)
    adverse=10*len(accepted)-positive
    s=saved['decisions'][name]
    assert (F(s['founder']),F(s['welfare']),F(s['adverse']))==(
        (positive-F(1,4)*adverse)/80,(positive-F(7,3)*adverse)/80,F(adverse,80))
for code,x in enumerate(child['order']):
    node=saved['repair']['plan']
    while node[0]=='read':
        node=node[2+bool(code & node[1])]
    assert node[1]==((x>>0 if x>=4 else x>>1)&1)
print('Independently verified layout counts, single and pair margins, terminal payoffs and all eight transferred answers.')
