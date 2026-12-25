"""Independent scalar model of ERM plus discrimination and dose-restricted fork replay."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import random,json,numpy as np
here=Path(__file__).resolve().parent
mask=json.loads((here/'selected.json').read_text())['mask']
rng=random.Random(1)
layers=[[rng.sample(range(n),3) for _ in range(k)] for n,k in [(5,7),(7,3)]]
@lru_cache(None)
def fit(x,m):
    pos=0
    for layer in layers:
        y=[]
        for g in layer:
            power=1+((mask>>pos)&1)
            y.append(min(range(m+1),key=lambda t:sum(abs(t-x[i])**power for i in g)))
            pos+=1
        x=y
    return tuple(x)
states=list(product(range(4),repeat=5))
trees=json.loads((here.parent/'cycle-422/method.json').read_text())
cost={k:0 for k in trees}
for x in states:
    for d in range(3):
        bits=tuple(int(t>d) for t in x)
        for name,tree in trees.items():
            while 'pins' in tree:
                obs=fit(tuple(b if v==-1 else v for b,v in zip(bits,tree['pins'])),1)
                tree=tree['next'][''.join(map(str,obs))]
                cost[name]+=1
            assert tree['answer']==(int(sum(bits)>=3) if name=='majority' else bits[0])
print('dose-restricted fork costs',cost,'all decisions correct')
# Exhaust every full-grid endpoint-pinning experiment for the affected learner.
X=np.array(states)
index=4**np.arange(4,-1,-1)
raw=np.array([fit(x,3) for x in states])
pins=np.array(list(product((-1,0,3),repeat=5)))
obs=raw[np.where(pins[None,:,:]==-1,X[:,None,:],pins[None,:,:])@index]
for d in range(3):
    truth=(X>d).sum(axis=1)>=3
    for mode,answer in [('dose',((obs>d)@np.array([4,2,1]))),('full',obs@np.array([16,4,1]))]:
        groups={}
        for i,row in enumerate(answer):groups.setdefault(tuple(row),[]).append(i)
        ambiguous=[v for v in groups.values() if len(set(truth[v]))==2]
        print('dose',d,mode,'ambiguous states',sum(map(len,ambiguous)),'example',
              [(states[next(i for i in ambiguous[0] if truth[i]==v)]) for v in (False,True)] if ambiguous else None)
# Stronger direct reconstruction with interior-valued interventions, if supported.
# Each root can be probed alone while fixing the remaining four to ordinary cutoffs.
import itertools
for i in range(5):
    tests=[]
    for anchors in itertools.product(range(4),repeat=4):
        cases=[anchors[:i]+(t,)+anchors[i:] for t in range(4)]
        tests.append(tuple(fit(c,3) for c in cases))
    parts=[len(set(v)) for v in tests]
    needed=1 if max(parts)==4 else next((2 for a,b in itertools.combinations(tests,2) if len(set(zip(a,b)))==4),None)
    if needed is None:
        signatures=list(zip(*tests))
        gaps=[(a,b) for a,b in itertools.combinations(range(4),2) if signatures[a]==signatures[b]]
        print('globally inseparable root levels',i,gaps)
        if not gaps:
            distinct=list(set(tests))
            assert any(len(set(zip(a,b,c)))==4 for a,b,c in itertools.combinations(distinct,3))
            needed=3
    print('interior-pin direct readout','root',i,'nonadaptive forks',needed)
