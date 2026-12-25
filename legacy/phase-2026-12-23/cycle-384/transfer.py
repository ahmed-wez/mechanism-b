"""Transfer the learned local membership rule after the set of surviving anchors is known."""
from decisions import *
from pathlib import Path
def ranked_mask(g,safe):
    # Deterministic grounded coordinate system for the three omitted sockets.
    labs=sorted({v for m in g for v in m[:3]})
    return {(m[0]==labs[0]): tuple(w for w in g if (w[0]==labs[0])==(m[0]==labs[0])) for m in g}
for n in (4,5):
    # Packet writer here must know which sockets will be omitted. Pick a fixed
    # three in advance; exchangeability gives the conditional result for any known triple.
    groups={}
    for m in permutations(range(n)):groups.setdefault(m[3:],[]).append(m)
    for safe in (False,True):
        value=F(0);den=0
        for g in groups.values():
            for part in ranked_mask(g,safe).values():
                for t,h in product(range(n),repeat=2):
                    value+=len(part)*pick(part,t,h,safe)[0];den+=len(part)
        print(n,safe,value/den)
        pick.cache_clear()
