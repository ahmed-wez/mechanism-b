"""Independent integer-score replay from the source and serialized selector."""
import collections, hashlib, json, sys
from fractions import Fraction as F
from pathlib import Path
p=Path(__file__).parent
result=json.loads((p/'results.json').read_text())
groups=collections.defaultdict(list)
for line in open(sys.argv[1]):
    r=json.loads(line)
    k=int(hashlib.sha256((r['id']+r['model_id']).encode()).hexdigest(),16)%3
    e=r['expert_annotations']
    groups[r['id']].append((r['model_id'],e[k],e[:k]+e[k+1:],r['turker_annotations']))
tests=set(result['test_articles'])
for d in ('consistency','fluency'):
    totals=collections.Counter()
    for i,rows in groups.items():
        if i not in tests:
            for m,_,ee,_ in rows:
                totals[m]+=sum(e[d] for e in ee)
    a,b,c=result['weights'][d]
    cells=[]
    for i in sorted(tests):
        rows=groups[i]
        scores=[a*totals[m]+100*b*first[d]+20*c*sum(t[d] for t in crowd) for m,first,_,crowd in rows]
        picked=[r for r,s in zip(rows,scores) if s==max(scores)]
        cells.append([F(sum(e[dim] for r in picked for e in r[2]),2*len(picked)) for dim in ('consistency','fluency')])
    means=[sum(col)/50 for col in zip(*cells)]
    assert list(map(float,means))==result['ratings'][d+'_learned'][1:]
    print(d,*means)
