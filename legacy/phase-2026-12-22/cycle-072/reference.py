"""Distinguish forecasting from order steering; compare paid trials with learning during real work."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from collections import defaultdict
import json
from market import produce,words,beta
from laboratory import timely

def transcripts():
    observed=[];actual=[]
    for steering in (0,1):
        counts=defaultdict(F);fit=F(0)
        for first,true,last,extra in product(range(2),repeat=4):
            tested=first==1
            label=extra if steering and tested else true
            ticket=(first,label if tested else None,label,last,1)
            counts[ticket]+=F(1,16);fit+=F(label==true,16)
        observed.append(counts);actual.append(str(fit))
    assert observed[0]==observed[1]
    return dict(identical_receipt_laws=True,actual_success=actual)
def run(count,depth,batch=False,fee=F(1,128)):
    good=timely(1,2,16,F(1,8))[0]
    # Monetary loss in bad mode is the forfeited true-fit payment on 1/4 of cases.
    # The press executed the same recorded schedule, hence the same physical stock and labor.
    bad=good-16*beta**3/4
    easy=produce(1,2,((0,0,0),),F(31,2))[0]
    direct=timely(1,2,16,F(1,2))[0]
    reserve=produce(2,2,words,16)[0]-F(1,2)
    blind=produce(1,2,words,16)[0]
    @lru_cache(None)
    def dp(n,k,p):
        if not n:return (F(0),F(0),F(0),F(0),'stop')
        def update(chance,ok,bad):
            pr=p*bad+(1-p)*ok
            return (chance*pr,p*bad/pr) if pr else (0,p)
        # Evidence from a real comparison can only arrive after production.
        informative=[update(F(1,2),1,F(1,2)),update(F(1,2),0,F(1,2)),(F(1,2),p)]
        options=[]
        for tag,margin,success,Fclient,obs in (
          ('predictable client',easy,F(1),0,[(1,p)]),
          ('ignore readings',blind,F(3,4),1,[(1,p)]),
          ('buy stock',reserve,F(1),1,[(1,p)]),
          ('independent read',direct,F(1),1,[(1,p)]),
          ('use desk',good*(1-p)+bad*p,1-p/4,1,informative),
          # Paid independent read plus comparison to the suspect desk on the vulnerable half.
          ('paired production',direct-F(1,16),F(1),1,informative)):
            jobs=n if batch else 1
            children=[(prob,dp(n-jobs,k,q)) for prob,q in obs if prob]
            immediate=(jobs*margin,F(0),jobs*Fclient*success,jobs*(1-Fclient)*success)
            scores=tuple(immediate[i]+sum(z*x[i] for z,x in children) for i in range(4))
            options.append((*scores,tag))
        if k:
            # Target an archived abundant-first case. A physical retained mate is independent
            # of the desk label; pass likelihood in steering mode is 1/2.
            obs=[update(1,1,F(1,2)),update(1,0,F(1,2))]
            kids=[(z,dp(n,k-1,q)) for z,q in obs if z]
            scores=tuple(sum(z*x[i] for z,x in kids)+(-fee,1,0,0)[i] for i in range(4))
            options.append((*scores,'targeted physical trial'))
        return max(options,key=lambda r:(r[0],r[2]+r[3],-r[1]))
    c,t,f,e,tag=dp(count,depth,F(1,2))
    return dict(sites=count,trial_limit=depth,simultaneous=batch,fee=str(fee),first=tag,cash=str(c),
                expected_paid_trials=str(t),flexible_filled=str(f),predictable_filled=str(e))
if __name__=='__main__':
    print(json.dumps(dict(identification=transcripts(),policies=[
        run(n,k,b) for n,k,b in ((1,0,False),(1,6,False),(4,0,False),(4,6,False),(4,6,True))]),indent=2))
