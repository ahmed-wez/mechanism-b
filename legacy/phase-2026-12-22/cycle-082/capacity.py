"""One additional read purchased from a retained copy: timing and physical custody."""
from itertools import combinations,product
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
import json
from exchange import H,READS,bit,utility
from options import E,K
TARGET=F(3059,192)
def frontier(mode):
    # Map total number of worlds using the extra resource to summed cash cost
    # without its fee. Fee may be charged once for reservation or only on use.
    @lru_cache(None)
    def dp(rows,h,available):
        n=len(rows);opts={0:n*utility(rows)[0]}
        if not h:return opts
        actions=[((a,),False) for a in READS]
        if available and mode!='serial':
            actions.extend((pair,True) for pair in combinations(READS,2)
                           if mode=='parallel' or pair[0][1]==pair[1][1])
        for ops,extra in actions:
            grouped=defaultdict(list)
            for r in rows:grouped[tuple(bit(r,op) for op in ops)].append(r)
            if len(grouped)==1:continue
            tmp={n*int(extra):n*len(ops)}
            for group in grouped.values():
                next_avail=available and not extra
                # Serial capacity can be exercised once after both ordinary slots.
                if mode=='serial' and h==1 and available:
                    sub={0:len(group)*utility(tuple(group))[0]}
                    best=min(dp(tuple(group),1,False).values())
                    if best<sub[0]:sub[len(group)]=best
                else:sub=dp(tuple(group),h-1,next_avail)
                combines={}
                for (i,v),(j,w) in product(tmp.items(),sub.items()):
                    k=i+j;candidate=v+w
                    if k not in combines or candidate<combines[k]:combines[k]=candidate
                tmp=combines
            for k,v in tmp.items():
                if k not in opts or v<opts[k]:opts[k]=v
        return opts
    raw=dp(H,2,True)
    return {F(k,12):v/12 for k,v in raw.items()}
def run():
    out=[]
    for mode in ('serial','same_phase','parallel'):
        book=frontier(mode)
        out.append(dict(mode=mode,free_price=min(book.values()),
                        reservation_limit=TARGET-min(book.values()),
                        use_price_limit=max((TARGET-v)/k for k,v in book.items() if k),
                        usage_at_zero_price=[k for k,v in book.items() if v==min(book.values())]))
    return out
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
