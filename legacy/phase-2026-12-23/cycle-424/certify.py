"""Compile exact teaching certificates via counterexample traces on the actual procedure."""
import json,random
from functools import lru_cache
from itertools import product
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
here=Path(__file__).resolve().parent
trees=json.loads((here.parent/'cycle-422/method.json').read_text())
rng=random.Random(1)
first=[rng.sample(range(5),3) for _ in range(7)]
last=[rng.sample(range(7),3) for _ in range(3)]
def vector(x,n):return tuple((x>>j)&1 for j in range(n))
def encode(bits):return sum(int(v)<<i for i,v in enumerate(bits))
def fit(x,change=None):
    vals=vector(x,5)
    for stage,groups in enumerate([first,last]):
        output=[]
        for j,g in enumerate(groups):
            votes=[vals[i] for i in g]
            if change and change[:2]==(stage,j):
                votes.extend([votes[change[2]]]*2)
            output.append(int(sum(votes)>len(votes)//2))
        vals=output
    return encode(vals)
def pin(x,mask):
    return encode(b if m==-1 else m for b,m in zip(vector(x,5),mask))
def key(out):return ''.join(map(str,vector(out,3)))
ref=[fit(i) for i in range(32)]
def compatible(a,y,b,z):
    return ((a&b!=a) or (y&z==y)) and ((a&b!=b) or (y&z==z))
def minimal(sets):
    keep=[]
    for m in sorted(set(sets),key=int.bit_count):
        if not any(k&m==k for k in keep):keep.append(m)
    return keep
def constraints(tree,label,harm_only):
    clauses=[]
    def walk(node,x,record,mask):
        if node is None or 'answer' in node:
            wrong=node is None or node['answer']!=label(x)
            harm=node is not None and node['answer']==1 and label(x)==0
            if (harm if harm_only else wrong):clauses.append(mask)
            return
        q=pin(x,node['pins'])
        for y in range(8):
            if all(compatible(q,y,a,z) for a,z in record):
                excluded=sum(1<<a for a,z in enumerate(ref) if not compatible(q,y,a,z))
                walk(node['next'].get(key(y)),x,record+[(q,y)],mask|excluded)
    for x in range(32):walk(tree,x,[],0)
    return minimal(clauses)
def optimal(cs):
    A=np.array([vector(m,32) for m in cs])
    sol=milp(np.ones(32),integrality=np.ones(32),bounds=Bounds(0,1),constraints=LinearConstraint(A,1,np.inf),
             options={'mip_rel_gap':0})
    assert sol.success
    idx=np.flatnonzero(sol.x>.5).tolist()
    assert all(any(m>>i&1 for i in idx) for m in cs)
    @lru_cache(None)
    def lower(family):
        if not family:return 0
        c=min(family,key=int.bit_count)
        return 1+min(lower(tuple(k for k in family if not (k>>i&1))) for i in range(32) if c>>i&1)
    assert lower(tuple(cs))==len(idx)
    return idx
def run(tree,x,table):
    while tree is not None and 'answer' not in tree:
        tree=tree['next'].get(key(table[pin(x,tree['pins'])]))
    return None if tree is None else tree['answer']
def truth(x):return int(x.bit_count()>=3)
certs={}
for name,label in [('majority',truth),('private',lambda x:x&1)]:
    for narrow in [False,True]:
        cs=constraints(trees[name],label,narrow)
        idx=optimal(cs)
        tag=name+('_safe' if narrow else '_exact')
        certs[tag]=idx
        print(tag,len(idx),'queries',idx,'minimal clauses',len(cs))
# Whole-function certification via the extremal Boolean points of each output.
forced=set()
for x in range(32):
    for j in range(3):
        above=[x|(1<<i) for i in range(5) if not x&(1<<i)]
        below=[x^(1<<i) for i in range(5) if x&(1<<i)]
        bit=lambda z:(ref[z]>>j)&1
        if (bit(x) and all(not bit(z) for z in below)) or (not bit(x) and all(bit(z) for z in above)):
            forced.add(x)
print('whole function',len(forced))
certs['whole']=sorted(forced)
(here/'certificates.json').write_text(json.dumps(certs,indent=2)+'\n')
for name,idx in certs.items():
    if not name.startswith('majority'):continue
    detected=missed=falsealarm=0
    for st,n in [(0,7),(1,3)]:
        for j,k in product(range(n),range(3)):
            tb=[fit(x,(st,j,k)) for x in range(32)]
            fails=any((run(trees['majority'],x,tb)==1 and not truth(x)) if name.endswith('safe')
                      else run(trees['majority'],x,tb)!=truth(x) for x in range(32))
            flagged=any(tb[i]!=ref[i] for i in idx)
            detected+=fails and flagged
            missed+=fails and not flagged
            falsealarm+=flagged and not fails
    print(name,'bad flagged, bad missed, valid flagged',detected,missed,falsealarm)
