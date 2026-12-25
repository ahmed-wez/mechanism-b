"""Compute separating receipts with and without false forfeitures on safe physical designs."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from adapter import entries,SWAP
from synthesis import MOUNTS,probe
import json
def law(s,interface):
    d=defaultdict(F)
    for w,(t,g,k,o,_,_) in entries(s,0):
        e=tuple(a!=b for a,b in zip(g,k))
        event={'anchors':t[:2],'service result':g,'first beneficiary':e[0],'second beneficiary':e[1],
               'joint breach':all(e),'paired errors':e,'sensor record':t,
               'all evidence':(t,k)}[interface]
        d[event]+=w
    return d
def rows():
    out=[]
    for view in ('anchors','service result','first beneficiary','second beneficiary','joint breach','paired errors',
                 'sensor record','all evidence'):
        ls={s:law(s,view) for s in MOUNTS}
        d,e=ls[MOUNTS[0]],ls[SWAP];z=set(d)|set(e)
        tv=sum(abs(d.get(k,0)-e.get(k,0)) for k in z)/2
        clean=sum((p for k,p in e.items() if k not in d),F(0))
        safe={s for s in MOUNTS if probe(s,1,2)}
        allowed=set().union(*(ls[s].keys() for s in safe))
        powers=[sum((p for k,p in ls[s].items() if k not in allowed),F(0)) for s in MOUNTS if s not in safe]
        out.append(dict(view=view,tv=tv,clean_single=clean,clean_all_min=min(powers),clean_all_max=max(powers)))
    return out
if __name__=='__main__':print(json.dumps(rows(),indent=2,default=str))
