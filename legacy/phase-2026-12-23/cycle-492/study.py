"""All transparent two-record deterministic curricula. Both records are always disclosed."""
from fractions import Fraction as F
from itertools import product
from collections import defaultdict
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
p=[F(49,50),F(6,25),F(11,20)]
weight=[F(1,10),F(3,10),F(6,10)]
assert sum(q*w for q,w in zip(p,weight))==F(1,2)
def positive(j,y):
    return 2*weight[j]*(p[j] if y else 1-p[j])
states=list(product(range(3),repeat=2))
mass=[[F(1,2)*positive(i,y)*positive(j,1-y) for y in (0,1)] for i,j in states]
def compile_policy(rows,order,loss):
    cells=defaultdict(lambda:[F(0),F(0)])
    for (i,j),k,m in zip(states,order,rows):
        key=(k,(i,j)[k])
        for y in range(2):cells[key][y]+=m[y]
    act={key:int(c[1]>loss*c[0]) for key,c in cells.items()}
    folded=defaultdict(F)
    for c in cells.values():
        if sum(c):folded[min(c)/sum(c)]+=sum(c)
    return act,dict(folded)
def score(rows,order,act):
    used=[m for pair,k,m in zip(states,order,rows) if act[k,pair[k]]]
    fp,tp=[sum((m[y] for m in used),F(0)) for y in range(2)]
    return (tp-fp/4,tp-3*fp,tp,fp)
def display(v):return [str(x) for x in v]
def run():
    bank=[]
    for order in product(range(2),repeat=9):
        act,fold=compile_policy(mass,order,3)
        bank.append((order,fold,score(mass,order,act)))
    template=bank[0][1]
    constrained=[r for r in bank if r[1]==template]
    high=lambda rows,i:max(rows,key=lambda r:r[2][i])
    # Direct private incumbent with all already available observations; early authority differs.
    dp=[sum((m[y] for m in mass if m[1]>m[0]/4),F(0)) for y in (0,1)]
    out=dict(first=display(bank[0][2]),second=display(bank[-1][2]),
             same_score_count=len(constrained),all_count=len(bank),
             constrained_private=display(high(constrained,0)[2]),constrained_human=display(high(constrained,1)[2]),
             unrestricted_private=display(high(bank,0)[2]),direct_net=str(dp[1]-dp[0]/4))
    (HERE/'results.json').write_text(json.dumps(out,indent=2))
    print(out)
if __name__=='__main__':run()
