"""Transfer loss-set science to paired instruments whose relative naming convention is unknown."""
from itertools import combinations
from functools import lru_cache
from collections import Counter
from portfolio import axes,trees,footprint,Path,json,part
parts=[[(z,z^(1<<a)) for z in range(8) if not z>>a&1] for a in range(3)]
choices={}
for m in range(256):
    k=footprint(m);choices[k]=min(choices.get(k,(1000,1000,0)),(trees[str(m)][0],m.bit_count(),m))
def assess(obs):
    # Only consulted calibration pairs are available to the constructor.
    unused=set(range(8))-set(obs.values())
    replicas=[{obs[z]} if z in obs else unused for z in range(8)]
    allowed=[]
    for a in range(3):
        safe=0
        for b in range(4): # 3 = B still has its original readout
            def code(v):return v if b==3 else v&~(1<<b)
            if all({code(v) for v in replicas[i]}.isdisjoint(code(v) for v in replicas[j]) for i,j in parts[a]):safe|=1<<b
        allowed.append(safe)
    return tuple(allowed)
@lru_cache(None)
def build(allowed):
    candidates=[]
    for a,(w,l,m) in choices.items():
        for b,(v,h,k) in choices.items():
            # All B-original cases are possible unless every B location loses it.
            # Even if all B sites lose it, separability from a backup implies it
            # from the original as well, so requiring the latter is harmless.
            if all(not a>>i&1 or (allowed[i] & (8 | b)) == (8 | b) for i in range(3)):
                candidates.append((w+v,l+h,m,k))
    return min(candidates)
def acquired_order():
    edges={tuple(pair) for partition in part for pair in partition}
    for k in range(9):
        for sample in combinations(range(8),k):
            if all(set(sample).intersection(edge) for edge in edges):
                return sample+tuple(z for z in range(8) if z not in sample)
def main():
    out={}
    for label,order in [('numeric',tuple(range(8))),('cover',acquired_order())]:
        levels=[Counter() for _ in range(8)]
        def visit(obs):
            k=len(obs);w,l,m,n=build(assess(obs))
            from math import factorial
            levels[k][w,l]+=factorial(8-k)
            if k<7:
                z=order[k]
                for image in set(range(8))-set(obs.values()):
                    obs[z]=image;visit(obs);del obs[z]
        visit({})
        assert all(sum(c.values())==40320 for c in levels)
        out[label]=[dict(mean_work=sum(w*v for (w,l),v in c.items())/(40320*16),
            mean_loss=sum(l*v for (w,l),v in c.items())/(40320*16),counts={str(k):v for k,v in c.items()}) for c in levels]
    print({k:[(round(r['mean_work'],4),round(r['mean_loss'],4)) for r in rows] for k,rows in out.items()})
    Path('calibration.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
