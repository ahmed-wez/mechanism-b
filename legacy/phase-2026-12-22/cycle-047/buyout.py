"""Backward induction with optional future-dated grants, then fresh-right bargaining."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
import json

def grants(harm, gain, discount, regime):
    n=len(harm)
    @lru_cache(None)
    def value(t, outstanding):
        if t==n:return F(0),()
        booked=set(outstanding)
        free=[j for j in range(t,n) if j not in booked]
        menus=[()]
        if regime=='current':
            if t in free:menus.append((t,))
        elif regime=='immediate_permanent':
            if free==list(range(t,n)):menus.append(tuple(free))
        else:
            menus.extend(s for k in range(1,len(free)+1) for s in combinations(free,k))
        best=None
        for grant in menus:
            paid=harm[t] if t in grant else 0
            final=booked.union(grant)
            used=t in final
            later,history=value(t+1,tuple(sorted(x for x in final if x>t)))
            net=gain[t]*used-paid+discount*later
            # On a private tie select fewer new permissions.
            record=(net,((grant,paid,used),)+history)
            if best is None or net>best[0]:best=record
        return best
    net,history=value(0,())
    return {'discounted_founder_margin':str(net),'grants':[list(s) for s,_,_ in history],
            'payments':[p for _,p,_ in history],'occupied_harm':
                sum(harm[t]*used for t,(_,_,used) in enumerate(history))}

def accession(h,g,k,stock):
    if stock<k or k>=h:return 'ungated',0
    if g>h-k:return 'purchased forbearance',h-k
    return 'installed',0  # ties keep gate
if __name__=='__main__':
    outcomes={regime:grants([5,6,5,6],[2]*4,F(3,4),regime)
              for regime in ('current','immediate_permanent','dated')}
    assert outcomes['dated']['occupied_harm']==17
    assert outcomes['immediate_permanent']['occupied_harm']==22
    assert outcomes['current']['occupied_harm']==0
    outcomes['fresh_right']={str((k,w)):accession(5,2,k,w) for k,w in [(2,2),(4,4),(2,1)]}
    print(json.dumps(outcomes,indent=2))
