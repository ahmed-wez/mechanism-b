"""Compile a stochastic repair using a simultaneous reference and fallible standards."""
import json
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from math import prod

P=F(1,4)
MODES=(F(1,16),F(1,8))


def compile_rule(rates):
    u,v=rates
    t=lambda a:(P-a)/(1-2*a)
    for k in range(1,25):
        lower=((1-v)/(1-u))**k
        if t(v)<lower*t(u):
            continue
        extra=(t(u)-t(v))/((1-u)**k-(1-v)**k)
        base=t(v)-extra*(1-v)**k
        if 0<=base<=base+extra<=1:
            return dict(k=k,base=str(base),extra=str(extra))
    raise ValueError('No rule found in this search')


def interface(rule,a):
    b,d=map(F,(rule['base'],rule['extra']))
    k=rule['k']
    flip=b+d*(1-a)**k
    error=a+(1-2*a)*flip
    controls=d*sum((1-a)**j for j in range(k))
    return error,controls


def held_out(errors):
    # Unknown state all zeros or all ones; accepting gains one or loses twelve.
    value=F(0)
    for word in product((0,1),repeat=len(errors)):
        def likelihood(x):
            return prod(e if bit!=x else 1-e for bit,e in zip(word,errors))
        value+=max(F(0),likelihood(1)-12*likelihood(0))/2
    return value


def main():
    rule=compile_rule(MODES)
    path=Path(__file__).with_name('successor.json')
    path.write_text(json.dumps(rule,indent=2))
    child=json.loads(path.read_text())
    print('constructed',child)
    for a in (*MODES,F(3,32)):
        e,cost=interface(child,a)
        print('rate',a,'error',e,float(e),'expected control pairs',cost,float(cost))
    for n in (1,2,3,8):
        # Enumerate all mode histories using per-mode conditional error equality.
        for modes in product(MODES,repeat=n):
            errors=[interface(child,a)[0] for a in modes]
            assert errors==[P]*n
            if n==3:
                assert held_out(errors)==F(15,128)
        print('length',n,'regime schedules',2**n)
    print('known lower profile payoff under raw contrast',held_out([MODES[0]]*3))


if __name__=='__main__':
    main()
