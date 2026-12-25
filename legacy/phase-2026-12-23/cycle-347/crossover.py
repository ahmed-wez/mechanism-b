"""Construct a within-person assay and learn a certificate acquisition order."""
from functools import lru_cache
from fractions import Fraction as F
from itertools import permutations
import sys,json
from assay import load
import numpy as np
groups,_,_=load(sys.argv[1]);tr=groups[0]
N=6;needed={3,4,5}
def done(state):
    missing=needed-set(state)
    return not missing or len(missing)>state.count(0)
def put(s,i,v):
    return s[:i]+(int(v),)+s[i+1:]
def remaining(s):
    return [i for i,x in enumerate(s) if not x]
def rows_cost(row,order):
    state=(0,)*N
    for n,i in enumerate(order,1):
        state=put(state,i,row[i])
        if done(state):return n
orders=list(permutations(range(N)))
fixed=min(orders,key=lambda o:sum(rows_cost(row,o) for row in tr))
nodes={}
@lru_cache(None)
def design(s):
    if done(s):return 0
    mask=np.all((np.array(s)==0)|(tr==s),axis=1)
    candidates=tr[mask];opts=[]
    for i in remaining(s):
        vals,counts=np.unique(candidates[:,i],return_counts=True)
        cost=1+sum(n*design(put(s,i,v)) for v,n in zip(vals,counts))/len(candidates)
        opts.append((cost,i))
    cost,i=min(opts)
    nodes[''.join(map(str,s))]=i
    return cost
initial=(0,)*6
design(initial)
packet=json.loads(json.dumps(nodes))
def acquire(row):
    s=initial
    while not done(s):
        key=''.join(map(str,s))
        i=packet.get(key,next(i for i in fixed if s[i]==0))
        s=put(s,i,row[i])
    return N-s.count(0),not (needed-set(s)),s
# Discover the offer probability that maximizes the smaller strict decision gap.
# Both contexts equiprobable. Enumerate implementable lottery probabilities.
def margin(t):
    return min(1-t,2*t-F(3,2))/2
options={F(i,j) for j in range(1,13) for i in range(j+1)}
t=max(options,key=margin)
out=[]
for group in groups:
    runs=[acquire(row) for row in group]
    assert all(hit==(needed<=set(row)) for (_,hit,_),row in zip(runs,group))
    opposite=0
    for row,(_,hit,state) in zip(group,runs):
        if not hit:continue
        # Transfer indexed alternatives and an executable contingent policy.
        ids=json.loads(json.dumps([state.index(value) for value in (3,4,5)]))
        low,mid,high=(int(row[i]) for i in ids)
        def totals(events):
            return [sum(rate*(max(base,v) if j==0 else abs(v-3)*int(v>base))
                        for base,v,rate in events) for j in (0,1)]
        A=totals([(low,high,F(1,2)),(mid,mid,F(1,2))])
        B=totals([(low,mid,F(1,2)),(mid,high,t/2),(mid,mid,(1-t)/2)])
        opposite+=int(A[0]>B[0] and A[0]+A[1]/2<B[0]+B[1]/2)
    out.append(dict(separated=opposite,n=len(group),eligible=sum(hit for _,hit,_ in runs),
         adaptive_reads=sum(v for v,_,_ in runs)/len(group),
         fixed_reads=sum(rows_cost(row,fixed) for row in group)/len(group)))
print(json.dumps(dict(t=str(t),margin=str(margin(t)),fixed=list(fixed),nodes=len(nodes),groups=out),indent=2))
