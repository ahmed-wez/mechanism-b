"""Bayesian posted prices after a public dispatch. Alternatives retain their own demand draws."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-104'))
from design import types,truth,score,lo,hi,deposit
from elicitation import values,prob
names=tuple(types)
prior=dict(L=F(1,2),F=F(1,4),I=F(1,4))
choices=('release','repair','keep')
def cancel(t,a):return prob(types[t][0],lo if a=='release' else hi,1)
def demand(t,price):
    group=values[4:] if t=='L' else values[:4]
    return F(sum(v>=price for v in group),4)
def price(mass):
    return max(values,key=lambda p:p*sum(mass[t]*demand(t,p) for t in names))
def responses(strategy):
    m1={t:prior[t]*cancel(t,strategy[t]) for t in names}
    m0={t:prior[t]-m1[t] for t in names}
    return [price(m) for m in (m0,m1)]
def expected(t,a,p):
    q=cancel(t,a)
    return (1-q)*demand(t,p[0])+q*demand(t,p[1])
def best(t,p,n):
    base=score(t,F(3,16),F(1,64),1,deposit[hi]-deposit[lo],F(3,16))
    pay={a:u-n*types[t][0]*expected(t,a,p) for a,u in base.items()}
    return [a for a,v in pay.items() if v==max(pay.values())]
def evaluate(strategy):
    p=responses(strategy);uninformed=price(prior)
    rev=F(0);sales=F(0);harm=F(0);buyer=F(0);accuracy=F(0)
    for outcome in (0,1):
        masses={t:prior[t]*(cancel(t,strategy[t]) if outcome else 1-cancel(t,strategy[t])) for t in names}
        accuracy+=max(masses['L'],masses['F']+masses['I'])
        for t,m in masses.items():
            d=demand(t,p[outcome])
            group=values[4:] if t=='L' else values[:4]
            rev+=m*p[outcome]*d;sales+=m*d;harm+=m*types[t][0]*d
            buyer+=m*sum(max(v-p[outcome],0) for v in group)/4
    outside=uninformed*sum(prior[t]*demand(t,uninformed) for t in names)
    return dict(prices=list(map(str,p)),blind_price=str(uninformed),profit_gain=str(rev-outside),
                sale_probability=str(sales),unrepresented_loss=str(harm),buyer_surplus=str(buyer),
                class_accuracy=str(accuracy))
def run():
    rows=[]
    for n in (0,1,2,3,4,5,6,10,100):
        eq=[]
        for actions in product(choices,repeat=3):
            s=dict(zip(names,actions));p=responses(s)
            if all(a in best(t,p,n) for t,a in s.items()):eq.append(dict(actions=actions,market=evaluate(s)))
        rows.append(dict(reuses=n,equilibria=eq))
    return rows
if __name__=='__main__': print(json.dumps(run(),indent=2))
