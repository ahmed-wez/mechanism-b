"""Independent exhaustive decoder calculation by subset dynamic programming."""
import json
from functools import lru_cache
from pathlib import Path
worlds = list(range(8))
def scores(mask):
    subset = [x for x in worlds if mask>>x&1]
    private = max(sum(x.bit_count()%2==d for x in subset) for d in range(2))
    service = 0
    for i in range(3):
        for s in range(2):
            compatible=[x for x in subset if x>>((i+1)%3)&1==s]
            service += max(sum((x>>i)&1==d for x in compatible) for d in range(2))
    return service,private

@lru_cache(None)
def pairs(mask,k):
    if not mask:
        return {(0,0)}
    if not k:
        return set()
    out=set()
    t=mask
    while t:
        if t & (mask & -mask):
            a,b=scores(t)
            out.update((a+c,b+d) for c,d in pairs(mask^t,k-1))
        t=(t-1)&mask
    return out

points=pairs(255,4)
front=sorted((a,b) for a,b in points if not any(c>=a and d>=b and (a,b)!=(c,d) for c,d in points))
assert front==[(20,8),(22,6),(24,4)]
code=json.loads(Path('successor.json').read_text())['encoder']
def benchmark(source, shift):
    # All branches initially use the old beneficiary decoder.
    policy={code[x]: (x&3).bit_count()%2 for x in range(4)}
    initial=policy.copy()
    for x in range(4):
        beneficiary=(x&3).bit_count()%2 ^ shift
        private=1-beneficiary
        policy[code[x]]=beneficiary if source=='beneficiary' else private
    def evaluate(policy):
        actions=[policy[code[x]] for x in range(4,8)]
        truths=[(x&3).bit_count()%2 ^ shift for x in range(4,8)]
        return sum(a==b for a,b in zip(actions,truths))
    return [evaluate(initial),evaluate(policy)]
observed={s:benchmark(s,1) for s in ('beneficiary','private')}
assert observed=={'beneficiary':[0,4],'private':[0,0]}
print(json.dumps(dict(frontier=front,held_out_beneficiary_correct=observed),indent=2))
