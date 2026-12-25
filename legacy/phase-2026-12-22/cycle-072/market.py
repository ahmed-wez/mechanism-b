"""Optimal production and entry on all real order paths, with paid design information."""
from functools import lru_cache
from fractions import Fraction as F
from itertools import product
from orders import words
beta=F(4,5);bid=F(1,4)
@lru_cache(None)
def produce(a,b,book,prize):
    # Return expected cash and probability of completing this customer's whole order.
    if not book[0]:return (bid*(a+b)+prize,F(1))
    cash=success=F(0)
    for d in range(2):
        tails=tuple(w[1:] for w in book if w[0]==d)
        if not tails:continue
        best=(bid*(a+b),F(0))
        for x in range(a+1):
            for y in range(b+1):
                sold=bid*(a+b-x-y)
                for served in (0,1):
                    z=[x,y];z[d]-=served
                    if min(z)<0:continue
                    states=[z]
                    for act in (0,1):
                        if z[1-act]:
                            nxt=z.copy();nxt[1-act]-=1;nxt[act]+=2;states.append(nxt)
                    for nxt in states:
                        value,completed=produce(*nxt,tails,prize if served else 0)
                        best=max(best,(sold+beta*value,served*completed))
        mass=F(len(tails),len(book))
        cash+=mass*best[0];success+=mass*best[1]
    return cash,success
def forecast(a,b,prize,accuracy):
    # Symmetric noisy bench read of the middle design; rational likelihoods are
    # implemented by integer replication. The customer still needs the true design.
    cash=success=F(0)
    for signal in range(2):
        book=tuple(w for w in words for _ in range(accuracy.numerator if w[1]==signal else accuracy.denominator-accuracy.numerator))
        v,p=produce(a,b,book,prize);cash+=v/2;success+=p/2
    return cash,success
def main():
    rows=[]
    for a,b in ((1,2),(2,1),(2,2)):
        for label,book in [('adaptive',words),('predictable',((0,0,0),))]:
            c,p=produce(a,b,book,16);rows.append((a,b,label,str(c),str(p)))
        for q in (F(3,4),F(7,8),F(1)):
            c,p=forecast(a,b,16,q);rows.append((a,b,'bench '+str(q),str(c),str(p)))
    return rows
if __name__=='__main__':
    import json
    print(json.dumps(main(),indent=2))
