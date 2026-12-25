"""Compile a reversible online implementation and audit a selective irreversible one."""
from itertools import product
from collections import Counter
from pathlib import Path
import json

def step(state, x, kind):
    last, seen=state
    return (x if kind!='evidence' else 0, (seen | (1<<(x-1)) if x else seen) if kind!='latest' else 0)

def compile_layers(n,kind):
    start=(0,0)
    labels=[start]
    layers=[]
    for _ in range(n):
        groups=[]
        for x in range(3):
            used=Counter()
            dest=[]
            for s in labels:
                v=step(s,x,kind)
                dest.append((v,used[v]))
                used[v]+=1
            groups.append(dest)
        keys=sorted(set().union(*map(set,groups)))
        address={k:i for i,k in enumerate(keys)}
        injections=[[address[k] for k in g] for g in groups]
        assert all(len(set(g))==len(labels) for g in injections)
        labels=[s for s,j in keys]
        layers.append((injections,labels))
    return layers

def widths(n,kind):
    counts={(0,0):1}
    for _ in range(n):
        incoming=[Counter() for x in range(3)]
        for s,m in counts.items():
            for x in range(3): incoming[x][step(s,x,kind)]+=m
        counts={s:max(c[s] for c in incoming) for s in set().union(*incoming)}
    return sum(counts.values())

for n in (1,2,4,8,16):
    print('width',n,*[widths(n,k) for k in ('latest','evidence','both')])
n=6
layers=compile_layers(n,'both')
tallies=Counter()
terminal=set()
for stream in product(range(3),repeat=n):
    address=0
    for t,x in enumerate(stream):
        injection,states=layers[t]
        address=injection[x][address]
        prefix=stream[:t+1]
        expected=sum(1<<(i-1) for i in (1,2) if i in prefix)
        assert states[address]==(x,expected)
    terminal.add((x,expected))
    for probe in (1,2):
        vulnerable=probe in stream
        for method,decline in [('recent',x==probe),('protected',vulnerable),('private',vulnerable)]:
            # A benign maintenance job earns 1 when eligible, loses 2 if vulnerable.
            # In a separate salvage offer, serving a vulnerable unit earns 1 and harms.
            tallies[method,'maintenance']+=0 if decline else (-2 if vulnerable else 1)
            sell=(method=='private' and vulnerable)
            tallies[method,'salvage']+=sell
            tallies[method,'harm']+=(vulnerable and not decline)+sell
print('joint logical states',len(terminal),'reversible',len(layers[-1][1]))
print('returns and harm',sorted((str(k),v) for k,v in tallies.items()))
# Serialize the compact irreversible updater and execute its lookup tables again.
states=sorted(terminal)
compact=[[states.index(step(s,a,'both')) for a in range(3)] for s in states]
path=Path(__file__).with_name('child.json')
path.write_text(json.dumps(dict(states=states,update=compact,start=states.index((0,0))),indent=2)+'\n')
model=json.loads(path.read_text())
for stream in product(range(3),repeat=n):
    addr=model['start']
    for x in stream: addr=model['update'][addr][x]
    assert model['states'][addr]==[stream[-1],int(1 in stream)+2*int(2 in stream)]
