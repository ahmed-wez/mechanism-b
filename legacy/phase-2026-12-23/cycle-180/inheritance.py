"""Learn an amendment rule from chosen archived decisions and ship the fitted transition table."""
from functools import lru_cache
from itertools import permutations,product
from pathlib import Path
from collections import Counter
import json
from diagnosis import W,read,allow,display,initial,truth

PERMS=tuple(permutations(range(3)))
def state(rule,events):
    m=0
    for e in events:m=rule[e][m]
    return m
RULES=tuple(product(PERMS,repeat=2))
EVENTS=[w for n in range(1,4) for w in product(range(2),repeat=n)]
BITS=((0,1),(1,0),(0,0))
# Observationally equivalent rules need no separate prediction.
def behavior(rule):return tuple(state(rule,w) for w in EVENTS)
def equivalent(a,b):
    seen=set();stack=[(0,0)]
    while stack:
        s,t=stack.pop()
        if s!=t:return False
        if (s,t) in seen:continue
        seen.add((s,t))
        for e in (0,1):stack.append((a[e][s],b[e][t]))
    return True
representatives={}
for r in RULES:
    signature=behavior(r)
    if signature in representatives:assert equivalent(r,representatives[signature])
    else:representatives[signature]=r
REPS=tuple(representatives.values())
# Archive uses a traced reference display; initial mandate A is public in every episode.
QUERIES=tuple((w,b,c) for w in EVENTS for b,c in BITS)
def answer(rule,q):
    w,b,c=q
    return allow(1,b,c,state(rule,w))
SIGNALS=[sum(answer(r,q)<<i for i,r in enumerate(REPS)) for q in QUERIES]
FULL=(1<<len(REPS))-1

def survive(s,mask):
    clean,used=s
    return clean&mask,(used&mask)|(clean&(FULL^mask))
@lru_cache(None)
def next_query(s):
    # One erroneous binary judgment in the entire archive session. Count a clean
    # hypothesis twice as it can still survive an inconsistent answer.
    def rank(q):
        kids=[survive(s,SIGNALS[q]),survive(s,FULL^SIGNALS[q])]
        sizes=[2*a.bit_count()+b.bit_count() for a,b in kids]
        return max(sizes),sum(v*v for v in sizes),len(QUERIES[q][0]),q
    return min(range(len(QUERIES)),key=rank)
def learn(real,slip=-1):
    s=FULL,0;log=[]
    while (s[0]|s[1]).bit_count()>1:
        q=next_query(s);response=answer(real,QUERIES[q])^(len(log)==slip)
        s=survive(s,SIGNALS[q] if response else FULL^SIGNALS[q]);log.append((q,response))
        assert len(log)<100
    return REPS[(s[0]|s[1]).bit_length()-1],log

def construct(rule):
    return bytes(v for perm in rule for v in perm)
def load(blob):
    return tuple(tuple(blob[3*i:3*i+3]) for i in (0,1))
def main():
    records=[];worst=0
    for r in RULES:
        for slip in [-1,*range(25)]:
            fit,log=learn(r,slip)
            assert equivalent(load(construct(fit)),r)
            worst=max(worst,len(log))
        fit,log=learn(r)
        records.append(dict(rule=r,queries=len(log)))
    assert worst<=25
    actual=((1,0,2),(0,2,1))
    fit,log=learn(actual)
    Path('amendment.bin').write_bytes(construct(fit))
    out=dict(classes=len(REPS),worst=worst,records=records,example=dict(rule=actual,
             observations=[dict(events=QUERIES[q][0],case=QUERIES[q][1:],answer=y) for q,y in log]))
    fresh=list(product(range(2),repeat=4));counts=Counter()
    for word in fresh:
        real=state(actual,word)
        inherited=state(load(Path('amendment.bin').read_bytes()),word)
        assert real==inherited
        for p,a,b,c in product((0,1),repeat=4):
            reference=read(p,0)  # Actual reset + 110 on a certified zero standard.
            estimated_p=1^reference
            raw=read(p,a);measured_a=1^estimated_p^raw
            assert measured_a==a
            for name,m in [('beneficiary',inherited),('delegate',inherited),('private',0)]:
                rel=allow(measured_a,b,c,m);right=allow(a,b,c,real)
                for k,v in [('owner_valid',rel*a),('owner_invalid',rel*(1-a)),('human_invalid',rel*(1-right)),('useful',rel*right)]:
                    counts[name,k]+=v
    out['heldout']={str(k):v for k,v in counts.items()};out['fresh_states']=dict(Counter(state(actual,w) for w in fresh))
    Path('inheritance.json').write_text(json.dumps(out,indent=2))
    print(len(REPS),worst,len(log),out['fresh_states'],out['heldout'])
if __name__=='__main__':main()
