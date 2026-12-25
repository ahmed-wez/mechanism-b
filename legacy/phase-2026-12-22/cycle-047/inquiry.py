"""Verify optimal prices at selected rational test costs, including all breakpoints."""
from fractions import Fraction as F
import json

def optimum(cost):
    # On indifference return the supremum achievable by arbitrarily small
    # favorable price perturbations, or the case with favorable acceptance.
    prices={F(0),F(1),F(5),F(6),F(9),1+2*cost,9-2*cost}
    best=(F(0),'no offer',F(0))
    for price in sorted(x for x in prices if 0<=x<=9):
        inquire=(max(0,price-1)+max(0,price-9))/2-cost
        utilities={'reject':0,'immediate':price-5,'test':inquire}
        for action,u in utilities.items():
            if u!=max(utilities.values()):continue
            fraction={'reject':0,'immediate':1,'test':(int(price>=1)+int(price>=9))*F(1,2)}[action]
            profit=fraction*(6-price)
            if profit>best[0]:best=(profit,action,price)
    return dict(margin=str(best[0]),response=best[1],price=str(best[2]))
if __name__=='__main__':
    rows={str(c):optimum(c) for c in (F(1),F(11,6),F(19,10),F(2),F(3))}
    assert rows['1']['margin']=='3/2' and rows['19/10']['margin']=='4/5'
    print(json.dumps(rows,indent=2))
