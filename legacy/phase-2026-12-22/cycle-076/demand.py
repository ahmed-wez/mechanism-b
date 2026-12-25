"""Beneficiary solves an exact finite-horizon inquiry, ordering and routing problem."""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import gcd
from discovery import pairings
import json

H=tuple(pairings(tuple(range(4))))
WORLD=[]
for j,wiring in enumerate(H):
    for k in (2,4):
        for shares in product(range(1,k),repeat=2):
            bins=[0]*4
            for (a,b),s in zip(wiring,shares):
                bins[a]=s;bins[b]=k-s
            WORLD.append((j,k,tuple(bins),9 if k==2 else 1))
ZERO=(F(0),)*4   # wrong final routes, paid orders, extra reads, controlled reference tests
def vector(weighted):
    return tuple(sum(p*v[i] for p,v in weighted) for i in range(4))
def add(v,i,c=1):
    return tuple(x+(c if j==i else 0) for j,x in enumerate(v))
def reduced(weights):
    g=gcd(*weights)
    return tuple(x//g for x in weights)
def solve(n,prior=(1,1,1),price=F(1,4),reference=F(1,2),extra=F(1,2),
          allow_order=True,public_address=False):
    costs=(F(12),price,extra,reference)
    def key(v):return (sum(a*b for a,b in zip(v,costs)),v[0],v[1],v[2],v[3])
    @lru_cache(None)
    def start(left,weights):
        if not left:return ZERO
        return turn(left,weights,tuple(i for i,w in enumerate(WORLD) if weights[w[0]]),())
    @lru_cache(None)
    def turn(left,weights,ids,seen):
        def mass(i):return weights[WORLD[i][0]]*WORLD[i][3]
        total=sum(map(mass,ids))
        def branch(label,fn):
            groups=defaultdict(list)
            for i in ids:groups[label(WORLD[i])].append(i)
            return vector([(F(sum(map(mass,g)),total),fn(tuple(g),l)) for l,g in groups.items()])
        def finish(group,k):
            post=[0]*len(H)
            for i in group:post[WORLD[i][0]]+=mass(i)
            return start(left-1,reduced(post))
        # Recipient's independent end-of-job use reveals k under either routing choice.
        after=branch(lambda w:w[1],finish)
        freq=sum(mass(i) for i in ids if WORLD[i][1]==2)
        candidates=[add(after,0,F(min(freq,total-freq),total))]
        if len(seen)<3:
            for j in range(4):
                if j in seen:continue
                v=branch(lambda w:w[2][j],lambda g,l:turn(left,weights,g,seen+(j,)))
                candidates.append(add(v,2,int(len(seen)>=2)))
        hset={WORLD[i][0] for i in ids}
        if reference is not None and len(hset)>1:
            for hh in hset:
                # Test whether the partner of port zero is the one belonging to hh.
                v=branch(lambda w:w[0]==hh,lambda g,l:turn(left,weights,g,seen))
                candidates.append(add(v,3))
        if allow_order and len(seen)<2:
            # Consult before the two booked read slots are exhausted. The desk uses
            # the slots itself, or completes the pair containing the first measured bin.
            j=seen[0] if seen else 0
            def answer(w):
                partner=next(b if a==j else a for a,b in H[w[0]] if j in (a,b))
                assert w[2][j]+w[2][partner]==w[1]
                return (w[1],partner if public_address else -1)
            v=branch(answer,lambda g,l:finish(g,l[0]))
            candidates.append(add(v,1))
        return min(candidates,key=key)
    v=start(n,prior)
    return dict(errors=v[0],orders=v[1],extra_reads=v[2],assays=v[3],
                buyer_loss=sum(a*b for a,b in zip(v,costs)))
def records():
    out=[]
    for n in (1,2,3):
        for name,kw in [('independent',dict(allow_order=False)),('sealed',{}),
                        ('address on receipt',dict(public_address=True)),('taught',dict(prior=(1,0,0)))]:
            out.append(dict(n=n,service=name,**solve(n,**kw)))
    return out
if __name__=='__main__':print(json.dumps(records(),default=str,indent=2))
