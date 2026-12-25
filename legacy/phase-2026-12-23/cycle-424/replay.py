"""Independent monotone-completion check on live, initially unlabelled requests."""
from pathlib import Path
import json,random
from itertools import product
from functools import lru_cache
here=Path(__file__).resolve().parent
tree=json.loads((here.parent/'cycle-422/method.json').read_text())['majority']
cert=json.loads((here/'certificates.json').read_text())
rng=random.Random(1)
net=[[rng.sample(range(n),3) for _ in range(k)] for n,k in [(5,7),(7,3)]]
configs=list(product((0,1),repeat=5))
masks=list(product((-1,0,1),repeat=5))
def num(x):return sum(a<<i for i,a in enumerate(x))
def heads(x,fault):
    for s,layer in enumerate(net):
        vals=[]
        for j,g in enumerate(layer):
            y=[x[k] for k in g]
            vals.append(y[fault[2]] if fault and fault[:2]==(s,j) else sorted(y)[1])
        x=vals
    return tuple(x)
old=[heads(x,None) for x in sorted(configs,key=num)]
table=lambda change:[heads(x,change) for x in sorted(configs,key=num)]
def query(x,mask):return sum(((x>>i)&1 if m<0 else m)<<i for i,m in enumerate(mask))
def ok(observations):
    # Lower envelope is a witness extension if it reproduces every recorded output bit.
    return all(not any(i&j==i and a[k]>b[k] for i,a in observations for k in range(3)) for j,b in observations)
def trace(x,t):
    obs=[]
    node=tree
    while node and 'answer' not in node:
        m=tuple(node['pins'])
        h=t[query(x,m)]
        obs.append((m,h))
        node=node['next'].get(''.join(map(str,h)))
    return obs,node and node['answer']
def replay(t,archive):
    pairs={}
    for x in range(32):
        obs,decision=trace(x,t)
        sig=tuple(obs)
        if sig not in pairs:
            possible=[a for a in range(32) if ok(archive+[(query(a,m),z) for m,z in obs])]
            pairs[sig]={int(a.bit_count()>=3) for a in possible}
        yield pairs[sig],decision
# Include one unmodified lineage plus each of 30 single-node scientific changes.
worlds=[None]+[(s,j,k) for s,layer in enumerate(net) for j in range(len(layer)) for k in range(3)]
for budget in [0,4,8,14]:
    idx=cert['majority_exact'] if budget==14 else cert['majority_safe'][:budget]
    counts=[0]*4 # certified positive, certified negative, unknown-positive, unknown-negative
    for change in worlds:
        t=table(change)
        for x,(ans,_) in enumerate(replay(t,[(i,t[i]) for i in idx])):
            target=int(x.bit_count()>=3)
            assert target in ans
            k=(1-target) if len(ans)==1 else (3-target)
            counts[k]+=1
    print('budget',budget,'certified positive/negative, unresolved positive/negative',counts)
# Actively choose a further intervention only if it resolves the decision for every
# monotone model consistent with the observed archive and live trace.
def fixed_output_sets(records):
    b=[sum(v<<i for i,v in enumerate(h)) for _,h in records]
    allowed=[]
    for q in range(32):
        lo,hi=0,7
        for (j,_),v in zip(records,b):
            if j&q==j:lo|=v
            if j&q==q:hi&=v
        allowed.append(sum(1<<y for y in range(8) if y&lo==lo and y&hi==y))
    return allowed
qmap=[[query(x,m) for x in range(32)] for m in masks]
for budget in [8,14]:
    idx=cert['majority_exact' if budget==14 else 'majority_safe']
    acquired, unresolved=[0,0],[0,0]
    for change in worlds:
        t=table(change)
        evidence=[(i,t[i]) for i in idx]
        cache={}
        for x in range(32):
            obs,_=trace(x,t)
            sig=tuple(obs)
            if sig not in cache:
                models=[]
                for cand in range(32):
                    rec=evidence+[(query(cand,m),h) for m,h in obs]
                    if ok(rec):models.append((cand,int(cand.bit_count()>=3),fixed_output_sets(rec)))
                if len({y for _,y,_ in models})==1:cache[sig]=None
                else:
                    cache[sig]=False
                    for action,qs in enumerate(qmap):
                        sets=[0,0]
                        for cand,y,z in models:sets[y]|=z[qs[cand]]
                        if sets[0]&sets[1]==0:
                            cache[sig]=(action,sets)
                            break
            choice=cache[sig]
            y=int(x.bit_count()>=3)
            if choice is False:unresolved[y]+=1
            elif choice is not None:
                a,sets=choice
                v=num(t[qmap[a][x]])
                assert sets[y]&(1<<v) and not sets[1-y]&(1<<v)
                acquired[y]+=1
    print('one additional fork, budget',budget,'newly certified negative/positive',acquired,'still unresolved',unresolved)
# 14-query certificate fails outside the monotone family: find a one-entry alteration.
for i in set(range(1,31))-set(cert['majority_exact']):
    for h in product((0,1),repeat=3):
        t=old.copy()
        t[i]=h
        if any(trace(x,t)[1] != int(x.bit_count()>=3) for x in range(32)):
            print('nonmonotone witness',i,old[i],h)
            assert not ok(list(enumerate(t)))
            quit()
