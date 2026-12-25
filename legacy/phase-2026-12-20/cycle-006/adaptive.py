from verify import *
from functools import lru_cache
from collections import Counter
columns=[{v[i] for v in values} for i in sites]
def possible(state,i):
    return sorted({values[k][i] for k,miss in state}|{-99})
def step(state,i,y):
    return tuple((k,miss+(values[k][i]!=y)) for k,miss in state if miss+(values[k][i]!=y)<=1)
def split(state,i):
    return [s for y in possible(state,i) if (s:=step(state,i,y))]
@lru_cache(None)
def repair(state):
    if len(state)<=1:return 0,None
    opts=[]
    for i in sites:
        succ=split(state,i)
        if state not in succ: opts.append((1+max(repair(s)[0] for s in succ),i))
    return min(opts)
def prefix_states():
    states={tuple((k,0) for k in range(len(values)))}
    for i in sites:
        states={child for s in states for child in split(s,i)}
    return states
def collect(x,linked=False,fault=1):
    state=tuple((k,0) for k in range(len(values))); log=[]
    def query(i):
        nonlocal state
        y=observe(i,x,linked)+5*int(len(log)==fault)
        state=step(state,i,y);log.append((i,y))
    for i in sites:query(i)
    while len(state)>1:query(repair(state)[1])
    return log,loads[state[0][0]]
if __name__=='__main__':
    states=prefix_states()
    hist=Counter(repair(s)[0] for s in states);out=Counter()
    for x in loads:
        for f in range(10):
            record,estimated=collect(x,fault=f)
            assert estimated==x;out[len(record)]+=1
    print(json.dumps(dict(prefix_states=len(states),repair_depth=dict(hist),test_lengths=out,max_pairs=6+max(hist)),indent=2))
