"""Exact finite receiver-best-response test, conditional on T2-226 cohort laws."""
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

root = Path(__file__).resolve().parent
row = json.loads((root.parent/'cycle-226/depth_results.json').read_text())['3'][1]
offers = (0, 150, 300, 450, 550, 700, 850, 1000)

def read_counts(raw):
    cells = [round(246*x) for x in raw]
    assert all(abs(246*x-count) < 1e-5 for x,count in zip(raw,cells))
    counts = Counter()
    for i, offer in enumerate(offers):
        counts[offer,0] = cells[i+8]
        counts[offer,1] = cells[i]-cells[i+8]
    assert min(counts.values()) >= 0 and sum(counts.values()) == 246
    return +counts

def extend(hist, single):
    result = Counter()
    for (y,r),a in hist.items():
        for (z,s),b in single.items():
            result[y+z,r+s] += a*b
    return result

def founder(counts):
    return Fraction(sum((1000-y)*n for (y,r),n in counts.items() if r==0),246)

h,p = (read_counts(row[k]) for k in ('ref','law'))
fh,fp = map(founder,(h,p))
assert fp-fh == Fraction(1100,246)
threshold = 1-fh/fp
a=b=Counter({(0,0):1})
rows=[]
for n in range(1,33):
    a,b = extend(a,h),extend(b,p)
    total=246**n
    assert sum(a.values())==sum(b.values())==total
    if n==3:  # independent enumerator over ordered draws of receipt types
        for hist,single in ((a,h),(b,p)):
            check=Counter()
            for x,y,z in product(single,repeat=3):
                check[x[0]+y[0]+z[0],x[1]+y[1]+z[1]]+=single[x]*single[y]*single[z]
            assert hist==check
    batch=Fraction(sum(v for k,v in b.items() if k not in a),total)
    linked=1-(1-Fraction(2,246))**n
    if n in (1,2,3,4,8,16,32):
        rows.append(dict(n=n, batch=float(batch),linked=float(linked),
                         batch_gap=float(fh-(1-batch)*fp),linked_gap=float(fh-(1-linked)*fp)))
print(json.dumps(dict(founder_H=str(fh),founder_P=str(fp),threshold=str(threshold),rows=rows),indent=2))
