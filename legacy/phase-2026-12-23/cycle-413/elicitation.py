"""Compile experiments on a parent evaluator and replay them after handoff."""
import json
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path

here=Path(__file__).resolve().parent
source=json.loads((here.parent/'cycle-412/child.json').read_text())
codes=source['codes']
# Erase names and canonicalize by an observable statistic, never by semantic identity.
raw=list(source['readings'].values())
def coarse(row):
    return tuple(F(sum(v for v,c in zip(row,codes) if c[0]==s),4) for s in (0,1))
low,high=sorted(raw,key=lambda r:coarse(r)[1],reverse=True)
assert coarse(low)==(F(1,2),F(-1,2)) and coarse(high)==(F(1,2),-1)
def mix(t):
    return [a+(b-a)*t for a,b in zip(low,high)]
def policy(t):
    return tuple(int(v>0) for v in mix(t))
def reply(t,q):
    p,orientation=q
    a,b=coarse(mix(t))
    return int(orientation*(p*a+(1-p)*b)>0)
def probes(limit,both):
    return [(p,s) for p in sorted({F(n,d) for d in range(1,limit+1) for n in range(d+1)})
            for s in ((1,-1) if both else (1,))]
def cells(qs):
    cuts={F(0),F(1)}
    for a,b in zip(low,high):
        if a!=b: cuts.add(F(a,a-b))
    for p,_ in qs:
        if p!=1: cuts.add((2*p-1)/(1-p))
    points=sorted(t for t in cuts if 0<=t<=1)
    return sorted(set(points)|{(a+b)/2 for a,b in zip(points,points[1:])})
def synth(limit,both):
    qs=probes(limit,both)
    ts=cells(qs)
    targets=[policy(t) for t in ts]
    masks={q:tuple(reply(t,q) for t in ts) for q in qs}
    for pair in combinations(qs,2):
        table={}
        for i,target in enumerate(targets):
            key=tuple(masks[q][i] for q in pair)
            if table.setdefault(key,target)!=target: break
        else: return pair,table
    return None
assert synth(8,True) is None
assert synth(9,False) is None
qs,table=synth(9,True)
print('queries',qs,'policies',len(set(table.values())))
compiled={'queries':[[str(p),s] for p,s in qs],
          'decoder':{''.join(map(str,key)):v for key,v in table.items()}}
file=here/'method.json'
file.write_text(json.dumps(compiled,indent=2)+'\n')
child=json.loads(file.read_text())
for t in cells(probes(9,True))+[F(n,120) for n in range(121)]:
    # Parent chooses from explicit lottery tickets via its original cardinal preferences.
    bits=[]
    for p,s in child['queries']:
        p=F(p)
        weights=[p if c[0]==0 else 1-p for c in codes]
        score=sum(w*v for w,v in zip(weights,mix(t)))/4
        bits.append(str(int(score>0 if s==1 else score<0)))
    assert tuple(child['decoder'][''.join(bits)])==policy(t)
print('decoder',child['decoder'])
# An alternative objective outside the fitted family preserves ALL coarse lottery responses.
alt=high.copy()
idx=[i for i,c in enumerate(codes) if c[0]==1]
i=next(i for i in idx if high[i]>0)
j=next(i for i in idx if high[i]<0)
alt[i],alt[j]=alt[j],alt[i]
assert coarse(alt)==coarse(high)
print('outside-family disagreements',sum((a>0)!=(b>0) for a,b in zip(alt,high)))
