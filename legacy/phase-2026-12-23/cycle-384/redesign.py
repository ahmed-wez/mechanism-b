"""Select a one-bit inheritance program for an unknown future service, rather than reconstruction."""
from decisions import *
maps=tuple(permutations(range(3)))
def assess(mask,safe):
    sums=[F(0)]*3
    for flag in (0,1):
        g=tuple(w for i,w in enumerate(maps) if (mask>>i)&1==flag)
        if not g:continue
        for t,h in product(range(3),repeat=2):
            row=pick(g,t,h,safe)
            for j,x in enumerate(row):sums[j]+=len(g)*x
    return tuple(x/54 for x in sums)
parity=sum(feature(w,'inversions')<<i for i,w in enumerate(maps))
for safe in (False,True):
    rows=[assess(i,safe) for i in range(32)]
    best=max(rows)
    print(safe,'reset',assess(0,safe),'parity',assess(parity,safe),'best',best,
          'example bit-one maps',[maps[i] for i in range(6) if rows.index(best)>>i&1])
