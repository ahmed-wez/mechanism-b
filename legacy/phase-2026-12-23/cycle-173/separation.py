"""Independently search all three-intervention implementations of the reference science."""
import json
from pathlib import Path
from functools import lru_cache
from math import ceil,log2
from itertools import product
from coupled import Scientist,commission

def main(mode,weights):
    image=json.loads(Path(f'{mode}-beneficiary.json').read_bytes())
    def reference(w):
        n=image;used=[]
        while 'q' in n:
            q,a=n['q'],n['a'];used.append(q)
            o=2 if (mode=='censored' and not a) else int(((w>>q)&1)==a)
            n=n['child'][str(o)]
        return tuple(sorted(used)),tuple(sorted(n['pred'].items()))
    labels=[reference(w) for w in range(256)]
    choices={}
    @lru_cache(None)
    def solve(worlds,used):
        if len(used)==3:
            return 0 if len({labels[w] for w in worlds})==1 else None
        valid=set(labels[worlds[0]][0])-set(used)
        for w in worlds:valid.intersection_update(labels[w][0])
        best=None
        for q,a in product(sorted(valid),(0,1)):
            groups={}
            for w in worlds:
                o=None if (mode=='censored' and a==0) else (((w>>q)&1)==a)
                groups.setdefault(o,[]).append(w)
            children=[solve(tuple(v),tuple(sorted((*used,q)))) for v in groups.values()]
            if None in children:continue
            reward=sum(children)+(a==0)*sum(weights[w] for w in worlds)
            if best is None or reward>best:
                best=reward;choices[worlds,used]=q,a
        return best
    allworlds=tuple(range(256))
    best=solve(allworlds,())
    assert best is not None
    # Independently replay the optimized constructor on every table including off-support.
    zs=[]
    for w in allworlds:
        worlds=allworlds;used=();zeros=0
        while len(used)<3:
            q,a=choices[worlds,used];zeros+=a==0
            if a or mode=='invertible':
                worlds=tuple(v for v in worlds if ((v^w)>>q)&1==0)
            used=tuple(sorted((*used,q)))
        assert labels[w][0]==used and all(labels[v]==labels[w] for v in worlds)
        zs.append(zeros)
    assert sum(k*v for k,v in zip(weights,zs))==best
    count=len(set(labels))
    return dict(signatures=count,zero_only_advice_bits=(ceil(log2(count)) if mode=='censored' else 0),
                fitted_max_zero=best/sum(weights),min_zero=min(zs),max_zero=max(zs),
                histogram={k:zs.count(k) for k in sorted(set(zs))},dp_states=solve.cache_info().currsize)
root=Scientist();commission(root,0,17001);s,_=root.build();commission(s,1,17002)
weights=[1+256*s.archive.get(w,0) for w in range(256)]
out={m:main(m,weights) for m in ['invertible','censored']}
Path('separation.json').write_text(json.dumps(out,indent=2))
print(out)
