"""Independently minimize the largest private regret over all prior intervals."""
import json
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from statistics import median
here=Path(__file__).resolve().parent
archive=json.loads((here/'findings.json').read_text())
data=load_wine()
ids,_=train_test_split(list(range(len(data.target))),test_size=.35,random_state=475,stratify=data.target)
def mix(line,p):return line[0]+p*(line[1]-line[0])
def intersections(lines):
    for a,b in combinations(lines,2):
        d=(b[1]-b[0])-(a[1]-a[0])
        if d:
            p=(a[0]-b[0])/d
            if 0<p<1:yield p
jobs=[]
knots={F(0),F(1)}
for job in archive['jobs']:
    pts=[(F(0),F(0)),(F(1),F(1))]
    for j in job['menu']:
        threshold=median(data.data[i,j] for i in ids)
        for high in (False,True):
            rates=[]
            for y in (False,True):
                cases=[i for i in ids if (data.target[i]==0)==y]
                rates.append(F(sum(int((data.data[i,j]>threshold)==high) for i in cases),len(cases)))
            pts.append(tuple(rates))
    def find_point(tree):
        if tree=='no':return pts[0]
        if tree=='yes':return pts[1]
        return pts[2+2*job['menu'].index(tree[0])+tree[1]]
    a,b=map(find_point,job['plans'])
    w=F(job['weight'])
    f,t=(w*x+(1-w)*y for x,y in zip(a,b))
    assert (f,t)==tuple(map(F,job['middle']))
    protective=[(1-4*x,2*y-1) for x,y in pts]
    prior=F(job['fit_prior'])
    assert max(mix(z,prior) for z in protective)==1-4*f==2*t-1
    lines=[(1-2*x,2*y-1) for x,y in pts]
    points={F(0),F(1),*intersections(lines)}
    opt=min(sorted(points),key=lambda p:max(mix(line,p) for line in lines))
    knots.update(points)
    jobs.append((lines,opt,(1-2*f,2*t-1)))
def regrets(u):
    return [max(mix(line,min(u,p)) for line in lines)-mix(ref,u) for lines,p,ref in jobs]
points=set(knots)
ordered=sorted(knots)
for l,r in zip(ordered,ordered[1:]):
    for (a,b),(c,d) in combinations(zip(regrets(l),regrets(r)),2):
        if (a-c)*(b-d)<0:points.add(l+(r-l)*(a-c)/(a-c+d-b))
answer=min(points,key=lambda u:max(regrets(u)))
gap=max(regrets(answer))
assert gap>=F(archive['private_regret_lower'])
print(json.dumps(dict(best_upper=str(answer),worst_regret=str(gap),
                      job_regrets=list(map(str,regrets(answer))),
                      candidates=len(points)),indent=2))
