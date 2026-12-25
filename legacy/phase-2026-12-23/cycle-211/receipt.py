"""Exact experiment: python3 receipt.py /path/to/public/data2_clean.csv."""
import ast,csv,hashlib,itertools,json,sys
from collections import Counter
from pathlib import Path
import numpy as np
p=Path(__file__).parent
source=Path(sys.argv[1])
with source.open(encoding='utf-8-sig') as f:
    rows=list(csv.DictReader(f,delimiter=';'))
series=Counter(tuple(ast.literal_eval(r['decision_list'])) for r in rows if r['rule_choice_accurate']=='TRUE')
assert len(series)==1
truth=next(iter(series))
# Use an anonymous multiset in a constructed environment. Ordering by frequency
# is just a coordinate choice. Random tie priorities can be supplied by the same
# jointly transported seed to all architectures.
h=tuple(sorted(Counter(truth).values(),reverse=True))+(0,)
assert sum(h)==10 and len(h)==6
w=np.array(list(itertools.permutations(range(1,7))),dtype=int)
def counts(n,k):
    if k==1:
        yield (n,)
    else:
        for j in range(n+1):
            for t in counts(n-j,k-1):yield (j,)+t
def learn(c):
    t=w@c
    sums=np.stack([np.bincount(t,weights=col,minlength=61).astype(int) for col in w.T],axis=1)
    choices=sums.argmax(1)
    hist=np.bincount(t,minlength=61)
    # Sum of actual future payoffs for the fitted posterior-maximizing reporting action.
    total=int(sums.max(1).sum())
    return total,{int(k):dict(n=int(hist[k]),action=int(choices[k]),rank_sums=sums[k].tolist()) for k in np.flatnonzero(hist)}
front=[]
best=None
bycost={}
for c in counts(10,6):
    moves=sum(max(0,x-y) for x,y in zip(c,h))
    score,_=learn(c)
    if moves not in bycost or score>bycost[moves][0]:bycost[moves]=(score,c)
for k in range(11):
    for cost,(score,c) in bycost.items():
        if cost==k and (best is None or score>best[0]):best=score,c,cost
    score,c,cost=best
    _,packets=learn(c)
    front.append(dict(cap=k,changes=cost,c=c,score=score,mean=score/720,receipts=len(packets)))
# Compile each distinct inherited investigation and replay all 720 physical laws.
experiments={}
for f in front:
    key=str(f['changes'])
    if key in experiments:continue
    c=f['c']
    _,packet=learn(c)
    packet=json.loads(json.dumps(packet))
    value=0;correct=0
    for wiring in w:
        receipt=int(wiring@c)
        a=packet[str(receipt)]['action']
        value+=wiring[a]
        correct+=wiring[a]==6
    assert int(value)==f['score']
    experiments[key]=dict(design=c,packets=packet,hits=int(correct))
out=dict(source=hashlib.sha256(source.read_bytes()).hexdigest(),h=h,verified_identity_programs=sum(series.values()),designs=sum(1 for _ in counts(10,6)),front=front,experiments=experiments)
(p/'results.json').write_text(json.dumps(out,indent=2)+'\n')
print(h,front)
