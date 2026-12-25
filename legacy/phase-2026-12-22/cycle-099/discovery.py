"""Known customer orders; operator can buy preliminary measurements instead of knowing its type."""
from functools import lru_cache
from fractions import Fraction as F
import json
from challenge import N,utility
prior_pay=[[sum(utility('seller',i,j,l) for i in range(N))/N for l in range(N)] for j in range(N)]

def run(cap,cost):
    @lru_cache(None)
    def node(n,h):
        w=[F(j,7)**h*(1-F(j,7))**(n-h) for j in range(N)]
        norm=sum(w);w=[z/norm for z in w]
        options=[(F(0),'out')]+[(sum(w[j]*prior_pay[j][l] for j in range(N)),l) for l in range(N)]
        if n<cap:
            p=sum(w[j]*F(j,7) for j in range(N))
            options.append((p*node(n+1,h+1)[0]+(1-p)*node(n+1,h)[0]-cost,'read'))
        return max(options,key=lambda z:z[0])
    counts={};reads=bad=F(0)
    for j in range(N):
        live={(0,0):F(1,N)}
        while live:
            nxt={}
            for (n,h),mass in live.items():
                if not mass:continue
                act=node(n,h)[1]
                if act=='read':
                    reads+=mass
                    for delta,p in ((1,F(j,7)),(0,1-F(j,7))):
                        key=(n+1,h+delta);nxt[key]=nxt.get(key,0)+mass*p
                else:
                    counts[j,act]=counts.get((j,act),0)+mass
                    bad+=mass*sum((act!='out' and i>=act)!=(i>=j) for i in range(N))/N
            live=nxt
    def buyer(i,r):
        return sum(mass*(V[i]-payment(r,j,l)) for (j,l),mass in counts.items() if l!='out' and r>=l)
    from challenge import V,price
    def payment(r,j,l):
        p=F(j,7)
        return sum(a*price[r,l,h] for h,a in enumerate(((1-p)**2,2*p*(1-p),p*p)))
    deviation=max(buyer(i,r)-buyer(i,i) for i in range(N) for r in range(N))
    return dict(max_preliminary_reads=cap,cost=str(cost),initial=node(0,0)[1],
                operator_net=str(node(0,0)[0]),expected_reads=str(reads),incorrect_trade_probability=str(bad),
                buyer_best_deviation=str(deviation))
if __name__=='__main__':print(json.dumps([run(n,F(1,1000)) for n in (0,1,3,6)],indent=2))
