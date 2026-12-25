"""Independent four-specimen certificate calculation and exact model-order witness."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import json
from discovery import TRAIN,trial,machine
def achievable(real):
    # At a leaf, a deployment releases the whole indistinguishable subset or none.
    # Keep the cheapest decision tree for every realized bitmask of releases.
    @lru_cache(None)
    def visit(pairs,depth):
        mask=sum(1<<z for z,s in pairs);opts={0:0,mask:0}
        if depth==0:return opts
        for op in range(5):
            groups={}
            for z,s in pairs:
                if op==4:t,y=0,2
                else:t,y=real[2*s+(op if op<2 else (z>>(op-2))&1)]
                groups.setdefault(y,[]).append((z,t))
            pool={0:len(pairs)}
            for g in groups.values():
                choices=visit(tuple(g),depth-1);updated={}
                for a,pa in pool.items():
                    for b,pb in choices.items():
                        updated[a|b]=min(updated.get(a|b,9999),pa+pb)
                pool=updated
            for m,c in pool.items():opts[m]=min(opts.get(m,9999),c)
        return opts
    return visit(tuple((z,0) for z in range(4)),3)
r=json.loads(Path('service.json').read_bytes())
for shift in ['readout','transition']:
    totals=[[0,0],[0,0]]
    for mask in range(64):
        real=machine(lambda s,x:(mask>>(2*s+x))&1) if shift=='readout' else tuple(
            ((s+x)%3,(mask>>(2*s+x))&1) for s,x in product(range(3),range(2)))
        opts=achievable(real)
        for i,goal in enumerate([10,8]):
            cases,cost=min([(-m.bit_count(),c) for m,c in opts.items() if not m&~goal])
            totals[i][0]-=cases;totals[i][1]+=cost
    for i,b in enumerate(['False','True']):
        row=r[shift][str(('identified',b))]
        assert totals[i]==[row[0],row[4]]
    print(shift,totals)
prefix=[(),(1,),(1,1)];suffix=[(0,),(1,0)]
signatures=[[trial(TRAIN,p+w)[len(p):] for w in suffix] for p in prefix]
assert len(set(map(tuple,signatures)))==3
print('Three physically distinguishable histories:',signatures)
