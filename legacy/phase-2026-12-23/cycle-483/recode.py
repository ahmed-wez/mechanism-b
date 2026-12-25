"""Let the successor choose any injective binary representation of the read count."""
from itertools import permutations
import json
import synth as s

rows=[]
for code in permutations(range(4),3):
    fields=[s.table(code[x+y]>>j&1 for x,y,_ in s.cases) for j in (0,1)]
    s.found.clear()
    s.synth(s.start,set(fields),1,[])
    # Both output fields are nonconstant, distinct and absent from the input wires.
    assert len(set(fields)-s.start)==2
    row=dict(code=code, fields=fields, optimal_sizes=[len(s.found[t]) if t in s.found else None for t in (s.human,s.private)])
    for n in (2,3):
        pool=[t for t,c in s.found.items() if len(c)<=n]
        best=max(pool,key=lambda t:s.evaluate(t,s.fit)[0])
        row[str(n)]=[best,s.evaluate(best,s.fit),s.evaluate(best,s.held)]
    rows.append(row)
(s.HERE/'recoding.json').write_text(json.dumps(rows,indent=2))
for j in (0,1):
    print(j,{n:sum(r['optimal_sizes'][j]==n for r in rows) for n in (2,3,None)})
print(next(r for r in rows if r['optimal_sizes'][1]==3))
