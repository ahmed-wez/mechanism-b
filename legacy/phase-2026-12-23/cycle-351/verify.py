"""Independent exact program comparisons and state-distinguishability witnesses."""
from fractions import Fraction as F
from itertools import product,combinations
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-346'))
from revision import load
groups,_,_=load(sys.argv[1])
result=json.load(open('results.json'))
def scores(rows,job,query,actions):
    totals=[0,0];ns=[0,0]
    for row in rows:
        g=0 if row[0]==5 else 1
        totals[g]+=int(row[job[actions[row[query]-1]]]);ns[g]+=1
    return [F(t,n) for t,n in zip(totals,ns)]
for job,record in zip(combinations((3,4,5),2),result['jobs']):
    for k in ('original','fusion','delegate','midpoint','repeat','A','B'):
        r=record[k];w=F(r['weight']);data=list(groups[0]) if k=='original' else list(groups[0])+list(groups[1])
        scores_by_policy=[scores(data,job,q,a) for q,a in product(range(3),product((0,1),repeat=5))]
        values=[w*a+(1-w)*b for a,b in scores_by_policy]
        assert r['index']==values.index(max(values))
    assert record['fusion']['index']==record['delegate']['index']
# The summary must support current use and merger with any named A singleton.
N=12; seen=set()
for bits in product((0,1),repeat=N):
    m=sum(bits)
    signature=(F(m,m+1),)+tuple(F(m+1-b,m+2-b) for b in bits)
    assert signature not in seen
    seen.add(signature)
print(f'All 21 fitted program choices verified by exact independent enumeration. All {len(seen)} source subsets had distinct continuation signatures.')
