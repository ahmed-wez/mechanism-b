"""Pareto frontier for identifying a new packager from fulfilled orders alone."""
from fractions import Fraction as F
from itertools import product
import json
def score(grants):
    info=excess=F(0)
    for q,active,pack in product(range(4),range(2),[1,3]):
        p=F(1,8)*(F(3,4) if active else F(1,4))
        served=min(grants[q],active*pack)
        identified=active and min(grants[q],1)!=min(grants[q],3)
        info+=p*identified; excess+=p*max(0,served-q)
    return info,excess
def optimum():
    rows={}
    for grants in product(range(4),repeat=4):
        i,e=score(grants)
        if i not in rows or e<rows[i]:rows[i]=e
    assert rows[F(3,8)]==0 and rows[F(9,16)]==F(3,32) and rows[F(3,4)]==F(3,8)
    return {str(i):str(rows[i]) for i in sorted(rows)}
if __name__=='__main__':print(json.dumps(optimum(),indent=2))
