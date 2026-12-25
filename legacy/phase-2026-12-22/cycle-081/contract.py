"""Exact incentive frontier over adaptive studies, including fortuitous prior discoveries."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json
from commissioning import costs,ops,W,synthesize,execute
def frontier(h,mode,start=W,opened=False):
    @lru_cache(None)
    def recurse(states,opened):
        n=len(states);local,b=costs(states);k=len({w[0] for w in states})
        certificate=int(k==1) if mode=='complete' else 3-k
        book={n*certificate:n*h*local}
        for query,fee,new_open,yes in ops(states,opened):
            if not yes or yes==states:continue
            no=tuple(w for w in states if w not in yes)
            for (x,a),(y,b) in product(recurse(yes,new_open).items(),recurse(no,new_open).items()):
                key=x+y;val=a+b+n*fee
                if key not in book or val<book[key]:book[key]=val
        return book
    return {F(k,len(start)):v/len(start) for k,v in recurse(start,opened).items()}

def bounds(h,mode):
    fr=frontier(h,mode);full=max(fr)
    minimum=min(fr.values());private=[k for k,val in fr.items() if val==minimum]
    price=max((fr[full]-v)/(full-k) for k,v in fr.items() if k!=full)
    return dict(private_score_range=[min(private),max(private)],minimum_private_cost=minimum,
                full_score=full,full_cost=fr[full],threshold=price,
                binding_scores=[k for k,v in fr.items() if k<full and (fr[full]-v)/(full-k)==price])
def ledger():
    # The coalition signs before commissioning. Real-site phase eliminations can
    # be replayed from the public reference measurements. Payments are escrowed.
    h=m=12;rate=F(5,4);deposit=2*rate
    plan=synthesize(h,4*rate);private=synthesize(h,0)
    rows=[]
    for w in W:
        lab,l,b,trace,states=execute(plan,w)
        base_lab,base_l,base_b,_,_=execute(private,w)
        # Research is paid before settlement. Each service account separately
        # reserves two read units per order. No income funds an earlier assay.
        capital=8;escrow=deposit
        opened=False
        for op,_ in trace:
            fee=2 if op[0]=='pair' else 1+(0 if opened else 2)
            capital-=fee;assert capital>=0
            opened|=op[0]=='standard'
        assert 8-capital==lab
        k=len({f for f,g in states});payment=rate*(3-k)
        assert payment<=escrow
        rows.append(dict(world=w,fee=lab,payment=payment,unused_deposit=escrow-payment,
                         founder_gain=(base_lab+h*base_l)-(lab+h*l)+payment,
                         outsider_gain=m*(base_b-b)-payment,peak_before_settlement=8-capital))
    means={k:sum((r[k] for r in rows),F(0))/6 for k in ('fee','payment','founder_gain','outsider_gain')}
    return dict(paths=rows,mean=means)
def run():
    return dict(full_bonus=bounds(12,'complete'),phase_bonus=bounds(12,'width'),ledger=ledger())
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
