"""Check equivalence via finite distinguishing words; replay saved assay trees exactly."""
from itertools import product
from fractions import Fraction as F
from pathlib import Path
import json
from landscape import codes,laws
from options import det
def output(c,word,n):
    i=0
    for b in word:i=c[n+2*i+b]
    return c[i]
old=(1,0,1,0,0,1)
words=[w for k in range(6) for w in product(range(2),repeat=k)]
neutral={c for c in codes if all(output(c,w,3)==output(old,w,2) for w in words)}
assert len(neutral)==52
def evaluate(tree,law):
    if 'query' in tree:
        a,s=divmod(tree['query'],2)
        p=F(str(law[a][s]))
        vals=[evaluate(sub,law) for sub in tree['branches']]
        return [(1-p)*x+p*y for x,y in zip(*vals)]
    c=tree['child']
    assert tuple(tree['base']) in neutral and sum(x!=y for x,y in zip(c,tree['base']))<=1
    result=[]
    for s in (0,1):
        A=[]
        for i,a in enumerate(c[:3]):
            p=F(str(law[a][s]))
            row=[F(j==i) for j in range(3)]
            for b,v in enumerate((1-p,p)):row[c[3+2*i+b]]-=F(4,5)*v
            A.append(row)
        result.append(det([[F(int(c[j]==s),5),*r[1:]] for j,r in enumerate(A)])/det(A))
    return result
reports=json.loads(Path('construction.json').read_text())
out={}
for key,row in reports.items():
    tree=json.loads(Path(key+'.json').read_text())
    v=[evaluate(tree,p) for p in laws.values()]
    x,y=[sum(q,F())/3 for q in zip(*v)]
    h=(x+y)/2;p=(x+2*y)/3
    assert abs(float(h)-row['H'])<1e-11 and abs(float(p)-row['P'])<1e-11
    out[key]=[str(h),str(p)]
print(json.dumps(out,indent=2))
