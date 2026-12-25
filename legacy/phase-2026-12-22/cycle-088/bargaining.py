"""Compare individual signatures, a capacity rule, and a prepaid physical renewal."""
from fractions import Fraction as F
from math import comb
from market import signals,analyze
import json

def sensitivity(n,high,high_on_tie=False):
    g=F(1,32);cost=[]
    for m in range(n+1):
        c=o=F(0)
        for p,h in signals(m,False):
            diff=high*(h+F(n-m,2))-2*n
            if diff>0 or (diff==0 and high_on_tie):
                c+=p*(h/m if m else 0)*(high-2);o+=p*(high-2)/2
        cost.append((c,o))
    marginal=[g-cost[j+1][0]+cost[j][1] for j in range(n)]
    return dict(high=str(high),high_on_tie=high_on_tie,min_join=str(min(marginal)),full_gain=str(g-cost[n][0]))
def verify_observations(n,m):
    # Independently visit every named menu record for the m consenting recipients.
    denominator=8**m; aggregate=subscriber=0
    for record in range(1<<m):
        k=record.bit_count()
        # Ten times the posterior expected count of high buyers in the whole group.
        expected10=10*k+2*(m-k)+5*(n-m)
        if 3*expected10<=20*n:continue
        weight=3**k*5**(m-k)
        aggregate+=weight
        subscriber+=weight*(5*k+(m-k))
    return F(aggregate,denominator),F(subscriber,5*m*denominator) if m else F(0)
def run():
    n=15;g=F(1,32); r=analyze(n,g)
    means=list(map(F,r['mean_recipient_payoffs']))
    max_fee=sum(F(comb(n,k),2**n)*max(0,F(3*k,n)-2) for k in range(n+1))
    premium=F(9,512)
    assert max_fee<premium<g-max(means)
    trigger,loss=verify_observations(n,n)
    assert loss==F(r['signed_loss_all'])
    return dict(min_join=str(min(map(F,r['join']))),full_loss=str(loss),
                group_high_price_probability=str(trigger),full_net=str(means[-1]),
                best_count=means.index(max(means)),best_mean=str(max(means)),
                full_information_seller_upside=str(max_fee),premium=str(premium),
                contract_net=str(g-premium),seller_margin_over_full_info=str(premium-max_fee),
                sensitivity=[sensitivity(n,h,t) for h,t in [(F(2999,1000),False),(F(3),False),(F(3),True),(F(3001,1000),False)]])
if __name__=='__main__':print(json.dumps(run(),indent=2))
