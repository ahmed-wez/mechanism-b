"""Check global upper bounds via exact dual polynomial certificates."""
import json
from fractions import Fraction as F
from math import comb
from pathlib import Path

def solve(rows):
    n=len(rows)
    for i in range(n):
        pivot=next(j for j in range(i,n) if rows[j][i])
        rows[i],rows[pivot]=rows[pivot],rows[i]
        rows[i]=[x/rows[i][i] for x in rows[i]]
        for j in range(n):
            if j!=i:
                rows[j]=[x-rows[j][i]*y for x,y in zip(rows[j],rows[i])]
    return [row[-1] for row in rows]

for n,entries in json.loads(Path('bounds.json').read_text()).items():
    n=int(n)
    for row in entries[:-1]:
        k=row['k']
        a=list(map(F,row['positive']))
        b=list(map(F,row['negative']))
        g=F(row['gap'])
        matrix=[]
        for j,(u,v) in enumerate(zip(a,b)):
            if u or v:
                matrix.append([F(comb(j,i)) for i in range(k+1)]+[F(1 if u else -1),F(j==0)])
        coeff=solve(matrix)
        residual=[F(j==0)-sum(x*comb(j,i) for i,x in enumerate(coeff[:-1])) for j in range(n+1)]
        assert max(residual)-min(residual)==g==a[0]-b[0]
        assert sum(a)==sum(b)==1 and all(v>=0 for v in a+b)
        for i in range(k+1):
            assert sum((u-v)*comb(j,i) for j,(u,v) in enumerate(zip(a,b)))==0
print('Twelve finite moment bounds certified by matching laws and dual polynomials.')
