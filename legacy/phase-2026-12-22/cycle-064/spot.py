"""Can commerce fund an independent late rescue and an informative comparison?"""
from fractions import Fraction as F
from itertools import product
from collections import defaultdict
import json
from market import v,dup,w,s,k
from founder import probs,late

def roster(st,price,cap=2):
    opts=[]
    for pair in product(('current','upgrade0','upgrade1','sale'),repeat=2):
        if pair.count('sale')>1 or any(pair.count(f'upgrade{i}')>st[i] for i in range(2)):continue
        revenue=3*pair.count('sale')
        for extra in range(cap+1):
            if price*extra>1+revenue:continue # high's one unit plus settled outside revenue
            uses=[(v[i],i) for i in range(2) if not st[i]]
            uses.extend((dup[i],i) for i in range(2))
            uses.extend((F(1,2),2) for _ in range(4)) # outside current salvage
            served=sorted(uses,reverse=True)[:pair.count('current')+extra]
            val=sum(z[0] for z in served)+revenue-price*extra
            val+=sum(w[i]*pair.count(f'upgrade{i}') for i in range(2))
            miss=sum(not st[i] and not any(z[1]==i for z in served) for i in (0,1))
            # Observe named deliveries, outside sales and original processing;
            # the operator never observes the absent underlying route on its own.
            trace=(tuple(sorted(pair)),extra,tuple(sorted(z[1] for z in served)))
            opts.append((val,trace,miss))
    return opts

def outcome(st,price,cap=2):
    opts=roster(st,price,cap)
    top=max(z[0] for z in opts)
    best={(trace,miss) for val,trace,miss in opts if val==top}
    return top,best

def evaluate(price,book):
    data={st:outcome(st,price) for st in probs}
    vals={}
    for acts in product((0,1),repeat=2):
        val=-sum(k[i]*acts[i] for i in (0,1))
        for z,p in probs.items():
            st=tuple(a*b for a,b in zip(acts,z))
            val+=p*(sum(v[i]*st[i] for i in (0,1))+data[st][0])
        vals[acts]=val
    winners=[a for a in vals if vals[a]==max(vals.values())]
    out=[]
    for acts in winners:
        relevant={tuple(x*y for x,y in zip(acts,z)) for z in probs}
        states=sorted(relevant)
        for selected in product(*(data[st][1] for st in states)):
            actions=dict(zip(states,selected))
            hist=defaultdict(list);cash=miss=0
            for z,p in probs.items():
                st=tuple(x*y for x,y in zip(acts,z))
                trace,m=actions[st];hist[trace].append(z)
                cash+=p*(F(1,2)*trace[0].count('sale')+(price-1)*trace[1])
                miss+=p*m
            for group in hist.values():
                p=sum(probs[z] for z in group)
                q=sum(probs[z] for z in group if not z[0])/p
                cash+=p*max(late(q,1),12*q-book if book is not None else F(0))
            out.append((cash,miss,acts))
    return dict(price=str(price),booking=str(book),efforts=winners,
                effort_margin=str(max(vals.values())-max(x for a,x in vals.items() if a not in winners)),
                cash_range=list(map(str,(min(z[0] for z in out),max(z[0] for z in out)))),
                missed_range=list(map(str,(min(z[1] for z in out),max(z[1] for z in out)))),
                state_choices={str(st):sorted({(x[1],m) for x,m in a}) for st,(_,a) in data.items()})
if __name__=='__main__':
    print(json.dumps([evaluate(price,book) for price in (F(3,2),F(29,16),F(31,16),F(17,8))
                      for book in (None,F(1,4))],indent=2))
