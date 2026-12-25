"""Exact menu comparisons and a finite independent-site replication audit."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json


def choice(fit, bad, v, loss):
    # Prior 1/2. A certified reply costs the worker a fresh Uniform[0,1] draw.
    silence_margin = ((1-fit)*v - (1-bad)*loss)/2
    value = (fit*v - fit**2 - bad**2)/2 + max(0, silence_margin)
    return value, silence_margin > 0


def menu(m, human):
    v = F(3*m, 2)
    loss = m * (F(1,2) + 4*human)
    prices = [F(i,8) for i in range(9)]
    options = [(choice(f,b,v,loss)[0],f,b) for f,b in product(prices,repeat=2)]
    exact = max(choice(min(1,v/2),0,v,loss)[0],
                choice(0,min(1,loss/2),v,loss)[0])
    assert max(options)[0] == exact
    winners = []
    for value,f,b in options:
        if value == exact:
            release = choice(f,b,v,loss)[1]
            winners.append(dict(fit=f,bad=b,release_silence=release,
                                unsafe_orders=m*(1-b)*release/2,
                                missed_good_orders=m*(1-f)*(not release)/2))
    return dict(gross=exact,blind=max(0,(v-loss)/2),menus=winners)


def replicate(n, budget, m, risk):
    # Values before contacting the next site. Stop after the last harm unit.
    states = [(F(0),F(0)) for h in range(budget+1)]
    for _ in range(n):
        nxt = [(F(0),F(0))]
        for h in range(1,budget+1):
            service=(1-risk)*(m+states[h][0])+risk*states[h-1][0]
            harm=(1-risk)*states[h][1]+risk*(1+states[h-1][1])
            assert risk*service == m*(1-risk)*harm
            nxt.append((service,harm))
        states=nxt
    return dict(service=states[-1][0],harm=states[-1][1])


if __name__ == '__main__':
    data = {f'{m} orders {kind}':menu(m,kind=='human')
            for m in (1,2,5) for kind in ('cash','human')}
    data['independent sites']=replicate(20,2,5,F(1,2))
    print(json.dumps(data,indent=2,default=str))
