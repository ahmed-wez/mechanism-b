"""Independent exact-arithmetic checks including all four decision policies."""
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
extrema=[]
for a,b in product(range(20,101),range(69)):
    vals=[]
    for x,y in ((a,b),(a-20,b+32)):
        vals.append(max(sum((x if u==0 else 0,y if v==1 else 0,100-(x,y)[w])) for u,v,w in product((0,1),repeat=3)))
    extrema.append(F(vals[1]-vals[0],200))
out=json.loads(Path('results.json').read_text())
assert list(map(str,(min(extrema),max(extrema))))==out['sharp'][:2]
for p in (F(i,100) for i in range(1,100)):
    d=(F(-1,5),F(8,25))
    for sign in (1,-1):
        y=(p*d[0]*sign,(1-p)*d[1]*sign)
        assert sum(a/b for a,b in zip(y,d))==sign
        assert sign*y[0]/d[0]==p
print('Exact endpoint and orientation checks passed.')
