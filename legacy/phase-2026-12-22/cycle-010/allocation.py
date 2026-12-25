"""Delayed matching with and without replacement; inspect correlated timing leakage."""
from fractions import Fraction as F
from itertools import permutations
from pathlib import Path
import json
root=Path(__file__).resolve().parent
def block(h,scheme):
    paths=sorted(set(permutations((1,1,1,0))))
    totals=[]
    for path in paths:
        seen=[];g=0;e=0
        for k in path:
            related=F(3-sum(seen),4-len(seen)) if scheme=='rolling' else F(3,4)
            omit=int(2>related*h)
            g+=omit*(2-k*h);e+=omit*(h-2);seen.append(k)
        totals.append((g,e))
    return [str(16*sum(F(v[i],len(paths)) for v in totals)) for i in (0,1)]
out={h:{s:block(h,s) for s in ('rolling','sealed batch')} for h in (5,6,10)}
assert [out[h]['rolling'] for h in (5,6,10)]==[['8','12'],['8','16'],['8','32']]
(root/'allocation.json').write_text(json.dumps(out,indent=2))
