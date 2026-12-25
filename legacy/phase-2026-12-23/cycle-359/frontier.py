"""All achievable harm counts on the upper service frontier of the preceding fork."""
from fractions import Fraction as F
from functools import cache
from itertools import product
import json
worlds=list(product((0,1),repeat=4))
effects={tuple(-1 if a[x]<0 or a[2+y]<0 else a[x]^a[2+y] for x,y in product((0,1),repeat=2))
         for a in product((-1,0,1),repeat=4)}
@cache
def envelope(states):
    values={}
    def record(h,v):
        values[h]=max(values.get(h,-10**6),v)
    for e in effects:
        hit=sum(o==worlds[i][j] for j,o in enumerate(e) for i in states)
        h=sum(o>=0 and o!=worlds[i][j] for j,o in enumerate(e) for i in states)
        record(h,4*hit)
    for j in range(4):
        l=tuple(i for i in states if not worlds[i][j])
        r=tuple(i for i in states if worlds[i][j])
        if l and r:
            for h,v in envelope(l).items():
                for k,w in envelope(r).items():
                    record(h+k,v+w-len(states))
    return values
values=envelope(tuple(range(16)))
slopes={h:F(v-values[0],4*h) for h,v in values.items() if h}
critical=max(slopes.values())
print(json.dumps(dict(hard_net=str(F(values[0],64)),threshold=str(critical),
    tying_expected_harms=[str(F(h,16)) for h in slopes if slopes[h]==critical],
    frontier={str(F(h,16)):str(F(v,64)) for h,v in sorted(values.items())}),indent=2))
