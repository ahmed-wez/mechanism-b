"""Synthesize a service-depth diagnostic and test it independently on larger inventories."""
from functools import lru_cache
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
from dispatch import viable
from continuation import compare
def moves(a,b,d):
    s=[a,b];s[d]-=1
    if min(s)<0:return []
    out=[s]
    for k in range(2):
        if s[1-k]:
            v=s.copy();v[k]+=2;v[1-k]-=1;out.append(v)
    return out
@lru_cache(None)
def survival(k,a,b,mono=False):
    if not k:return F(1)
    ds=(0,) if mono else (0,1)
    return sum((max((survival(k-1,*s,mono) for s in moves(a,b,d)),default=F(0))
                for d in ds),F(0))/len(ds)
def run():
    training=list(product(range(4),repeat=2))
    depth=next(k for k in range(5) if all((survival(k,a,b)==1)==viable(a,b) for a,b in training))
    path=Path(__file__).with_name('duration-method.json')
    path.write_text(json.dumps(dict(depth=depth,service='one genuine order per shift',
                        conditions=['both call types possible after every history','no outside seed delivery',
                                    'full-yield press and observed stock as calibrated']),indent=2)+'\n')
    depth=json.loads(path.read_text())['depth']
    universe=list(product(range(10),repeat=2))
    assert all((survival(depth,a,b)==1)==viable(a,b) for a,b in universe)
    candidates=[((a,b),survival(depth,a,b)) for a,b in universe if not viable(a,b)]
    return dict(depth=depth,max_nonviable_success=str(max(v for _,v in candidates)),
                most_convincing=[s for s,v in candidates if v==max(z for _,z in candidates)],
                single_type_twelve=str(survival(12,1,2,True)),
                tests=[dict(channel=name,**compare(depth,16,source=src,monotype=single))
                       for name,src,single in [('independent dealer',True,False),('one order type',False,True)]])
if __name__=='__main__':print(json.dumps(run(),indent=2))
