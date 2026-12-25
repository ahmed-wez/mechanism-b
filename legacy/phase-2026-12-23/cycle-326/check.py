"""Independent rational polynomial projection and a factored construction."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
def dot(x,y):
    return sum(a*b for a,b in zip(x,y))
def project(v,probes,target):
    rows=[[F(x)**j for j in range(len(v))] for x in probes]
    mat=[[dot(a,b) for b in rows]+[target(x)-dot(a,v)] for a,x in zip(rows,probes)]
    for i in range(len(mat)):
        div=mat[i][i]
        mat[i]=[v/div for v in mat[i]]
        for j in range(len(mat)):
            if i!=j:
                m=mat[j][i]
                mat[j]=[a-m*b for a,b in zip(mat[j],mat[i])]
    return [v[j]+sum(a[j]*b[-1] for a,b in zip(rows,mat)) for j in range(len(v))]
sites=list(map(F,(-3,-1.5,.5,3)))
def fraction(d,probes,target,reference):
    count=0
    for v in product((-3,-1,1,3),repeat=d+1):
        w=project([v[0]+F(1,8),*v[1:]],probes,target)
        count+=all((dot(w,[x**i for i in range(d+1)])>0)==(reference(x)>0) for x in sites)
    return F(count,4**(d+1))
for k,v in json.loads(Path('results.json').read_text()).items():
    for (q,_),rate in zip(v['development_designs'],v['test_by_design']):
        assert fraction(int(k),q,lambda x:1,lambda x:1)==rate
g=lambda x:1-F(x*x,2)
for name,records in json.loads(Path('discovery.json').read_text())['results'].items():
    target=g if name=='beneficiary' else lambda x:-g(x)
    for q,a,b in records:
        assert fraction(2,q,target,g)==a and fraction(2,q,target,lambda x:-g(x))==b
    # Fit a single feedback-routing coefficient after the physical gain is known.
    beta=target(0)/g(0)
    assert all((beta*g(x)>0)==(target(x)>0) for x in sites)
# An equally smooth, non-factored rival matches all agreeing traces and the one
# conflict at zero, while reversing a held-out decision.
assert g(0)+2*0==g(0) and (g(F(3))+2*3>0)!=(g(F(3))>0)
print('Independent rational child counts, factored control and misspecification witness passed.')
