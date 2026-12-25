"""Check rare-state thresholds and the physical capacity behind a spot rescue."""
from fractions import Fraction as F
from math import comb
from adoption import actions
import json
def terminal(p):
    vals=[]
    for cash,missing,learn,desc in actions:
        before=(1-p)*cash[0]+p*cash[1]
        risk=(1-p)*missing[0]+p*missing[1]
        vals.append((before,risk))
    # Bench can identify state, then margin is 1.5 in P and 1 in T safely.
    bench=(1-p)*F(3,2)+p-((1-p)*F(5,16)+p*F(7,16))
    safe=max([c for c,l in vals if not l]+[bench])
    # Bench followed by harmful known-state policies can matter in general.
    # Include every terminal continuation after the bench in the price bound.
    for c0,l0,_,_ in actions:
        for c1,l1,_,_ in actions:
            vals.append(((1-p)*(c0[0]-F(5,16))+p*(c1[1]-F(7,16)),(1-p)*l0[0]+p*l1[1]))
    bound=max((c-safe)/l for c,l in vals if l)
    return dict(p=str(p),safe=str(safe),break_even_total_loss_price=str(bound))
def pooling(n,p,common):
    pmf=([1-p]+[F(0)]*(n-1)+[p] if common else
         [comb(n,i)*p**i*(1-p)**(n-i) for i in range(n+1)])
    losses=[sum(prob*max(0,2*i-k) for i,prob in enumerate(pmf)) for k in range(2*n+1)]
    costs=[F(k,8)+miss for k,miss in enumerate(losses)]
    opt=[k for k,c in enumerate(costs) if c==min(costs)]
    return dict(common=common,loss_at_four=str(losses[4]),optimal_capacity=opt,
                loss_range=[str(losses[max(opt)]),str(losses[min(opt)])])
if __name__=='__main__':print(json.dumps(dict(thresholds=[terminal(F(1,d)) for d in (8,16,32)],
                                               banks=[pooling(8,F(1,8),x) for x in (False,True)]),indent=2))
