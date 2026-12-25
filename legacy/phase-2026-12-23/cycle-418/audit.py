from collections import defaultdict
from itertools import product
def signals(x):
    u,v,p=x
    return -2*u-v-p,-u-v+2*p
def read(x,k,b):return max(-1,min(1,signals(x)[k]+b))
groups=defaultdict(list)
for x in product((-1,0,1),repeat=3):groups[(read(x,0,0),read(x,1,0))].append(x)
for f,expected in [(lambda x:x,36),(lambda x:x[1]>0,28),(lambda x:x[2]>0,7)]:
    total=0
    for g in groups.values():
        if len(set(map(f,g)))==1:continue
        penalties=[]
        for k,b in product(range(2),range(-4,5)):
            sub=defaultdict(list)
            for x in g:sub[read(x,k,b)].append(x)
            penalties.append(sum(len(c) for c in sub.values() if len(set(map(f,c)))>1))
        total+=len(g)+min(penalties)
    print(total)
    assert total==expected
