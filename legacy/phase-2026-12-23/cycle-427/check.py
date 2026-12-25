"""Alternate construction of all scientific worlds and physical replay of compiled programs."""
from itertools import combinations,product
from pathlib import Path
import json
from fractions import Fraction as F
here=Path(__file__).resolve().parent
pairs=list(combinations(range(4),2))
def run(sequence,order):
    achieved=set()
    marks=0
    for i,x in enumerate(sequence):
        if all(a in achieved for a,b in order if b==x):achieved.add(x)
        else:marks+=1<<i
    return marks,achieved
posets=[]
for labels in product((-1,0,1),repeat=6):
    relation={((a,b) if z==1 else (b,a)) for (a,b),z in zip(pairs,labels) if z}
    if all((a,d) in relation for a,b in relation for c,d in relation if b==c):posets.append(relation)
assert len(posets)==219
for name,ts in [(4,[(x,) for x in range(4)]),(6,pairs)]:
    for info,k in product(('dense','sparse'),(0,2)):
        initial=json.loads((here/f'policy-{name}-{info}-{k}.json').read_text())
        money=research_harm=service_harm=0
        for w in posets:
            tree=initial
            while 'order' in tree:
                s=tree['order'];bits,_=run(s,w)
                money-=len(ts)*len(s);research_harm+=len(ts)*bits.bit_count()
                tree=tree['next'][str(bits if info=='dense' else int(bits!=0))]
            for t,s in zip(ts,tree['jobs']):
                bits,completed=run(s,w)
                money+=8*(6*set(t).issubset(completed)-len(s));service_harm+=8*bits.bit_count()
        print(name,info,k,'net, research and service damage',
              *[str(F(v,219*len(ts))) for v in (money,research_harm,service_harm)])
