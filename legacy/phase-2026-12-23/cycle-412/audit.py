"""Direct finite experiment on the physical simulator, independent of fitted transitions."""
from itertools import product
from functools import lru_cache
import json
from pathlib import Path
p=Path(__file__).resolve().parent
c=json.loads((p/'child.json').read_text())
tags=[5,2,7,0,6,3,1,4]
def column(word):
    states=tags[:]
    for letter in word:
        states=[(s+1)%8 if letter=='L' else 7-s for s in states]
    return tuple(s//4 for s in states)
costs={}
for n in range(9):
    for letters in product('LR',repeat=n):
        costs.setdefault(column(letters),n+1)
assert len(costs)==8
# Unit cost of each read or pulse = 1/16 payoff units. Sum over eight equiprobable starts.
for source,values in c['readings'].items():
    @lru_cache(None)
    def opt(ids):
        options=[0,16*sum(values[i] for i in ids)]
        for obs,cost in costs.items():
            groups=[tuple(i for i in ids if obs[i]==b) for b in (0,1)]
            if all(groups):
                options.append(sum(opt(g) for g in groups)-len(ids)*cost)
        return max(options)
    v=opt(tuple(range(8)))
    print(source,'maximum net in units of 1/128 per request:',v)
    assert v=={'beneficiary':64,'production':72}[source]
