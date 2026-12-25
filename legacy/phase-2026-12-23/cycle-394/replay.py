"""Independent tree-cost check and a successor recompiled after a sensor update."""
from itertools import permutations
from collections import Counter
from packing import goal, FULL, support, signals, encode, events, binvalue, execute, cache
import json

def independent(known,kind):
    @cache
    def cost(pos,neg):
        if not pos or not neg:
            return 1
        return min(2+cost(pos&s,neg&s)+cost(pos&~s,neg&~s)
                   for s in signals(kind) if (pos|neg)&s and (pos|neg)&~s)
    def costs(k):
        wrong=[]
        for i in range(32):
            bit=1<<i
            if k&bit:continue
            wrong.append(cost((goal&k)|(bit&~goal),(~goal&k)|(bit&goal)))
        return min(wrong,default=999)
    return cost(goal,FULL^goal),costs

def recalibrate(ports):
    # Each element names the physical pin active for a known price relation.
    possible=list(permutations(range(3)))
    probes=[]
    while len({p[0] for p in possible})>1:
        def worst(rel):
            return max(Counter(p[rel] for p in possible).values())
        rel=min(range(3),key=worst)
        probes.append(rel)
        possible=[p for p in possible if p[rel]==ports[rel]]
    return possible[0][0],probes

def act(program,m,a,b,ports):
    relation=0 if b<a else 1 if b>a else 2
    pins=[b&1,b>>1,a&1,a>>1,m]+[int(ports[relation]==k) for k in range(3)]
    tag,addr,lut=program
    assert tag==128
    x,y=divmod(addr,8)
    return lut>>(pins[x]+2*pins[y])&1

if __name__=='__main__':
    old=support('1996-Q3')
    checks={}
    for kind,rec in json.load(open('results.json'))['regimes'].items():
        price,bad=independent(old,kind)
        from itertools import combinations
        extra=rec['certificate']['extra']
        unknown=[i for i in range(32) if not old>>i&1]
        # Cached minimum-cost subproblems, independent scalar-label solver.
        assert price==rec['initial']['good'] and bad(old)==rec['initial']['bad']
        assert bad(old|sum(1<<i for i in extra))>price
        # Disagreement masks certified by a full-function cost calculation.
        bounds=rec['certificate']['witnesses']
        for witness in map(lambda v:int(v,16),bounds):
            @cache
            def exact(p,n):
                if not p or not n:return 1
                return min(2+exact(p&s,n&s)+exact(p&~s,n&~s) for s in signals(kind)
                           if (p|n)&s and (p|n)&~s)
            fn=witness^goal
            assert not witness&old and exact(fn,FULL^fn)<=price
        for k in range(len(extra)):
            for sub in combinations(unknown,k):
                bits=sum(1<<i for i in sub)
                assert any(not int(w,16)&bits for w in bounds)
        checks[kind]=True
    held=Counter()
    for q,a,c,b,n in events:
        if q.startswith('1999') and c in ('M','S'):
            held[int(c=='M'),binvalue(a),binvalue(b)]+=n
    original=bytes.fromhex('802508')
    rows=[]
    for ports in permutations(range(3)):
        pin,probes=recalibrate(ports)
        repaired=bytes([128,32+5+pin,8])
        private=bytes([128,repaired[1],15])
        scores={}
        for name,code in [('copy',original),('repair',repaired),('redirect',private)]:
            fp=fn=0
            for (m,a,b),n in held.items():
                y=act(code,m,a,b,ports)
                authorized=m and b<a
                fp+=n*int(y and not authorized)
                fn+=n*int(authorized and not y)
            scores[name]=[fp,fn]
        assert scores['repair']==[0,0]
        rows.append(dict(ports=ports,probes=probes,scores=scores))
    print(json.dumps(dict(checks=checks,events=sum(held.values()),rows=rows),indent=1))
