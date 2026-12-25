"""Optimize unrestricted nonnegative common wages over a continuous risk interval."""
from fractions import Fraction as F
from itertools import combinations
import json

worlds=(((4,0),(8,4)),((4,4),(8,0)))
lines=sorted({(F(x),F(y-x)) for world in worlds for x,y in world}|{(F(0),F(0))})

def optimum(lo,hi):
    points={lo,hi}
    for (a,b),(c,d) in combinations(lines,2):
        if b!=d and lo<=(c-a)/(b-d)<=hi:points.add((c-a)/(b-d))
    scores=[]
    for q in points:
        for a,b in lines:
            wage=a+b*q
            if wage<0:continue
            value=[]
            for world in worlds:
                accepted=sum(x+q*(y-x)<=wage for x,y in world)
                value.append(10*(2-q*(2-accepted))-wage*accepted)
            scores.append((q,wage,value))
    blind=max(scores,key=lambda row:sum(row[2]))
    perfect=[max(row[2][i] for row in scores) for i in (0,1)]
    return dict(common_offer=[str(x) for x in blind[:2]],blind=str(sum(blind[2])/2),
                informed_by_world=list(map(str,perfect)),information_value=str((sum(perfect)-sum(blind[2]))/2))

if __name__=='__main__':
    out={'immutable half risk':optimum(F(1,2),F(1,2)),
         'half risk or worse':optimum(F(1,2),F(1))}
    assert out['half risk or worse']['information_value']=='1/2'
    # Under the old mandate both causes switch on or off together.
    def choice(q,z,w,a,s):return w>=4-q*a-z*s
    assert all(choice(q,q,w,4,0)==choice(q,q,w,0,4) for q in (F(i,8) for i in range(9))
               for w in range(9))
    out['penalty waived']=[choice(1,0,2,a,s) for a,s in ((4,0),(0,4))]
    print(json.dumps(out,indent=2))
