"""Decision-directed alternatives can stop, abstain, guess, or pay for more science."""
from itertools import permutations, combinations,product
from functools import cache
from fractions import Fraction as F
from experiment import feature
import json
@cache
def pick(g,t,h,safe):
    n=len(g[0]);m=len(g)
    options=[(F(0),F(0),F(0))]
    for s in range(n):
        harm=sum(w[s]==h for w in g)
        if not (safe and harm):
            options.append((F(sum(w[s]==t for w in g),m),-F(harm,m),F(0)))
    for s,x in product(range(n),repeat=2):
        l=tuple(w for w in g if w[s]==x)
        if not 0<len(l)<m:continue
        r=tuple(w for w in g if w[s]!=x)
        rows=[pick(a,t,h,safe) for a in (l,r)]
        val,neg,reads=[(len(l)*rows[0][i]+len(r)*rows[1][i])/m for i in range(3)]
        options.append((val-F(1,4),neg,reads-1))
    return max(options) # favor less harm, then fewer reads, at equal net value
def run():
    # Fix holes by relabeling sockets. Average retained-label orders and both packet values.
    out={}
    for n,k in product((4,5),(2,3)):
        for bit,safe in product((False,True),repeat=2):
            groups={}
            for w in permutations(range(n)):
                key=(w[k:],feature(w,'inversions') if bit else None)
                groups.setdefault(key,[]).append(w)
            sums=[F(0)]*3;den=0
            for ws in groups.values():
                for t,h in product(range(n),repeat=2):
                    vals=pick(tuple(ws),t,h,safe)
                    den+=len(ws)
                    for j,v in enumerate(vals):sums[j]+=len(ws)*v
            out[str((n,k,bit,safe))]=[str(x/den) for x in sums]
            pick.cache_clear()
    return out
if __name__=='__main__':print(json.dumps(run(),indent=2))
