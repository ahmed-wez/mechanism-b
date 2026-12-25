"""Independent encoding-first search, integer arithmetic at rational prices."""
from itertools import product
from fractions import Fraction
from compiler import solve

worlds=list(product((0,1), repeat=3))
def partitions(prefix):
    if len(prefix)==8:
        yield prefix
        return
    for nxt in range(min(4,max(prefix)+2)):
        yield from partitions(prefix+[nxt])

def check(price):
    n,d=price.numerator,price.denominator
    best=-1
    count=0
    for grouping in partitions([0]):
        count+=1
        value=0
        for m in set(grouping):
            group=[w for w,k in zip(worlds,grouping) if k==m]
            for i in (0,1):
                for hot in (0,1):
                    value+=max(sum((1 if hot else 3)*d*(a==w[i])+hot*n*(a==w[2]) for w in group) for a in (0,1))
        best=max(best,value)
    assert count==2795
    result=solve(4,price)
    assert result[0]==Fraction(best,d)
    print(str(price),str(result[0]),result[1],flush=True)

for p in [0,1,2,Fraction(9,4),Fraction(5,2),3,8]:
    check(Fraction(p))
