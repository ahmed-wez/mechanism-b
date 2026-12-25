"""Independent truth-table masks; dynamically choose when to stop at a priced query."""
import json
from functools import cache
from itertools import product

raw=json.load(open('results.json'))
def table(i):
    return [(i>>(3-k))&1 for k in range(4)]
def protocols(link):
    # With a link left can report x, right can implement any selected binary table.
    if link:return set(product((-1,0,1),repeat=4))
    options=set()
    for left in product((-1,0,1),repeat=2):
        for right in product((-1,0,1),repeat=2):
            options.add(tuple(-1 if a<0 or b<0 else (a+b)%2 for a in left for b in right))
    return options
def optimize(link,private):
    opts=protocols(link)
    @cache
    def best(states):
        trials=[]
        for p in opts:
            wins=loss=0
            for i in states:
                for v,t in zip(p,table(i)):
                    wins+=v==t
                    loss+=v>=0 and v!=t
            if private or loss==0: trials.append((4*wins,loss,loss))
        for k in range(4):
            a=tuple(i for i in states if table(i)[k]==0)
            b=tuple(i for i in states if table(i)[k]==1)
            if a and b:
                u,low,hi=best(a);v,l,h=best(b)
                trials.append((u+v-len(states),l+low,h+hi))
        top=max(t[0] for t in trials)
        return top,min(l for v,l,h in trials if v==top),max(h for v,l,h in trials if v==top)
    v,lo,hi=best(tuple(range(16)))
    return [v/64,lo/16,hi/16]
for name in ('safe','accuracy'):
    for stage in raw[name]:
        assert all(sum(r[1:])==4 for r in stage['records'])
out={f'{l}_{p}':optimize(l,p) for l in (False,True) for p in (False,True)}
assert len(raw['packet_library'])==12
for i in range(16):
    hits=[]
    for a,b,c,d in raw['packet_library']:
        effect=[(x+y)%2 if min(x,y)>=0 else -1 for x,y in [(a,c),(a,d),(b,c),(b,d)]]
        if all(x<0 or x==y for x,y in zip(effect,table(i))):hits.append(sum(x>=0 for x in effect))
    assert max(hits)==(2 if sum(table(i))%2 else 4)
print(json.dumps(out,indent=2))
