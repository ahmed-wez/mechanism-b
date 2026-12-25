"""Costed independent service confirmation when informed reports are fallible."""
from fractions import Fraction as F
from itertools import product
import json
from reports import HIGH
def investigate(eta,horizon,use_signals):
    total=reads=releases=F(0); starts=[]
    for s1,s2 in product(range(2),repeat=2):
        prob=[(1-eta if s else eta) if use_signals else F(1,2) for s in (s1,s2)]
        choices=[(F(0),F(0),F(0),None)]
        for i in (0,1):
            nr=F(1);win=F(0)
            for typ in (0,1):
                hit=F(3,4)*(prob[i] if typ else 1-prob[i])
                other=(1-prob[1-i] if typ else prob[1-i])
                if F(3,4)*other*horizon*HIGH>F(1,4):
                    nr+=hit;win+=hit*F(3,4)*other
            choices.append((horizon*HIGH*win-nr/4,nr,win,i))
        best=max(choices,key=lambda x:(x[0],-x[1]))
        v,r,w,i=best
        if i is not None:starts.append((s1,s2,i))
        total+=v/4;reads+=r/4;releases+=w/4
    return dict(net=str(total),reads=str(reads),verified_pairs=str(releases),starts=starts)
if __name__=='__main__':
    print(json.dumps({str((t,use)):investigate(F(1,8),t,use) for t in (1,2,3) for use in (False,True)},indent=2))
