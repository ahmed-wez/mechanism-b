"""Execute a sale after the beneficiary can inspect the recovered outlet."""
import json
from fractions import Fraction as F
from itertools import product
from revision import plate,train
from investigation import winners

class Till:
    def __init__(self):
        self.cash={'buyer':F(6),'family':F(1),'outside':F(0),'lab':F(0)}
    def pay(self,who,to,amount):
        assert 0<=amount<=self.cash[who]
        self.cash[who]-=amount;self.cash[to]+=amount

def sell(a,s,share,split,compensate,fee):
    t=Till();alpha=F(1,2);p=F(1,2)
    for payer,portion in [('family',alpha),('buyer',1-alpha)]:
        t.pay(payer,'lab',portion*fee)
    d,y=plate((0,1,2),a,s)
    t.pay('buyer','family',alpha*d)
    # Both follow-up offers supply one basic unit; only the incumbent can also
    # recover the secondary unit. If none can be recovered that offer is unavailable.
    price=p+alpha if split else alpha+share*p
    renew=bool(y and 2-price>1-p)
    if renew:
        t.pay('buyer','family',price)
        if compensate:t.pay('family','outside',(1-share)*p)
    else:
        t.pay('buyer','family',share*p);t.pay('buyer','outside',(1-share)*p)
    gross=1+d+int(renew)
    assert sum(t.cash.values())==7
    return (t.cash['family']-1,t.cash['buyer']-6+gross,t.cash['outside'],
            d+y,renew)

def run():
    r=(0,1,2);U=train(r);fees=(F(9,8),F(5,4),F(11,8));budget=F(11,8)
    prior=[F(1,3)]*3;human=winners(U,prior,fees,budget)[0]
    _,test,policy=human
    totals=[]
    for share,comp in product((F(0),F(1,2),F(1)),(False,True)):
        money=[F(0)]*5
        for s,w in enumerate(prior):
            out=sell(policy[s],s,share,True,comp,fees[test])
            money=[v+w*x for v,x in zip(money,out)]
        exact=0
        for a,s in product(range(3),repeat=2):
            f,h,o,u,renew=sell(a,s,share,True,comp,0)
            if (f==share/2+F(u,2) and h==F(1,2)+F(u,2)):exact+=1
            if comp: assert o==(1-share)/2
        totals.append(dict(affiliate_share=str(share),compensate=comp,split_states=exact,
                           average=list(map(str,money))))
    assert test==0 and [policy[i] for i in range(3)]==[0,1,1]
    return dict(provisional=0,chosen_test=test,policy=[policy[i] for i in range(3)],
                cost=str(fees[test]),mean_net_service=str(human[0]),table=totals)
if __name__=='__main__':print(json.dumps(run(),indent=2))
