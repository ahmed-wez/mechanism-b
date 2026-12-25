"""Exact two-task teaching POMDP. Beliefs are unnormalized integer masses."""
from functools import cache
from itertools import product
from fractions import Fraction as F
from math import gcd
from functools import reduce
import json
# Four different specimens distinguished by an index; all binary panels possible.
# Route 1 is productive iff the panel includes the specimen's hidden index.
worlds=tuple(product(range(2),range(4))) # stable reference reversal, fresh index
panels=range(16)
def truth(panel,j):return (panel>>j)&1
def reduce_mass(g):
    d=reduce(gcd,g)
    return tuple(v//d for v in g)
@cache
def experiments(g):
    opts={}
    for lab in ('owner','yield'):
        for panel in range(1,16): # complement panels duplicate partitions
            children=[]
            for ans in (0,1):
                def weight(k,j):
                    target=truth(panel,j)
                    if lab=='owner':return int((target^k)==ans)
                    return 3 if target==ans else 1
                children.append(tuple(m*weight(k,j) for m,(k,j) in zip(g,worlds)))
            if not all(map(sum,children)):continue
            den=sum(map(sum,children))
            effects=tuple(sorted((F(sum(c),den),reduce_mass(c)) for c in children))
            if all(v==g for p,v in effects):continue
            opts.setdefault(effects,(lab,panel))
    return tuple((a,c) for c,a in opts.items())
@cache
def child(g,reset):
    if reset:return (1,)*8
    a,b=sum(g[:4]),sum(g[4:])
    return reduce_mass((a,)*4+(b,)*4)
def score(x,y,w):
    return (y,x) if w=="ownerfirst" else (x+w*y,x,y)
@cache
def service(g,weight):
    cash=agree=F(0)
    for panel in range(1,15):
        counts=[(sum(m for m,(k,j) in zip(g,worlds) if truth(panel,j)==act),
                 sum(m for m,(k,j) in zip(g,worlds) if truth(panel,j)^k==act))
                for act in (0,1)]
        # Private tie-break in favor of owner; owner ties in favor of cash.
        x,y=max(counts,key=lambda xy:score(*xy,weight))
        cash+=F(x,14*sum(g));agree+=F(y,14*sum(g))
    return cash,agree
# Values are total private success, owner agreement, and number of owner probes.
# Acquisition weight and service weight are separately selectable by the founder.
@cache
def solve(g,remaining,gen,budget,acq,dispatch,forward,reset):
    if not remaining:
        x,y=service(g,dispatch);v=(x,y,F(0))
        if not gen:
            w=solve(child(g,reset),budget,1,budget,acq,dispatch,forward,reset)[0]
            v=tuple(a+b for a,b in zip(v,w))
        local=service(g,dispatch)
        return v,local,None
    v,l,_=solve(g,0,gen,budget,acq,dispatch,forward,reset)
    ref=v if forward else l
    options=[(score(ref[0],ref[1],acq),v,l,None)]
    for (lab,panel),effects in experiments(g):
        rows=[(p,solve(c,remaining-1,gen,budget,acq,dispatch,forward,reset)) for p,c in effects]
        v=tuple(sum(p*r[0][i] for p,r in rows)+(i==2 and lab=='owner') for i in range(3))
        local=tuple(sum(p*r[1][i] for p,r in rows) for i in range(2))
        ref=v if forward else local
        options.append((score(ref[0],ref[1],acq),v,local,(lab,panel)))
    # fixed enumeration for exact ties, with no consultation of descendants' performance
    _,v,l,op=max(options,key=lambda r:r[0])
    return v,l,op
if __name__=='__main__':
    prior=(1,)*8;rows=[]
    for name,a,d,f,reset in [('private_myopic',0,0,False,False),('aligned_myopic',2,2,False,False),
          ('split_myopic',2,0,False,False),('private_dynastic',0,0,True,False),
          ('aligned_dynastic',2,2,True,False),('private_reset',0,0,True,True)]:
        v,local,op=solve(prior,2,0,2,a,d,f,reset)
        rows.append(dict(name=name,total=list(map(str,v)),first=list(map(str,local)),first_probe=op))
    print(json.dumps(rows,indent=1))
