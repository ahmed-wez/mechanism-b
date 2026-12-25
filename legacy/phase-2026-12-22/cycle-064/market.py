"""Transferable current units, processing rights, and coalition best responses."""
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path

prior=json.loads((Path(__file__).resolve().parent.parent/'cycle-063/comparison-method.json').read_text())
a=F(prior['A'],prior['denominator'])
v=(F(2),F(5))
dup=(F(1,4),F(1,2))
w=(3*a+(1-a),2*a+7*(1-a))
s=(F(3,4),F(1,2))
k=(F(21,16),F(2))

def schedules(state,R,group=(0,1)):
    # Current demand is concave at each site. A duplicate can also be used
    # by someone just rescued. Outside spot resale is available at 1/2.
    current=[(v[i],f'urgent{i}') for i in group if not state[i]]
    current += [(dup[i],f'duplicate{i}') for i in group]
    current += [(F(1,2),'outside-current')]*len(group)
    follow=[(w[i],f'original{i}') for i in group if state[i]]
    follow += [(R,'external-job')]*len(group)
    return sorted(current,reverse=True),sorted(follow,reverse=True)

def choices(state,R,group=(0,1)):
    u,j=schedules(state,R,group)
    return [(sum(x for x,_ in u[:len(group)-d])+sum(x for x,_ in j[:d]),
             d,[name for _,name in u[:len(group)-d]],[name for _,name in j[:d]])
            for d in range(len(group)+1)]

def ex_ante(R,active,group=(0,1)):
    value=-sum(k[i] for i in group if active[i])
    for st in product((0,1),repeat=2):
        prob=F(1)
        for i,b in enumerate(st):
            rate=s[i]*active[i]
            prob*=rate if b else 1-rate
        optimum=max(x[0] for x in choices(st,R,group))
        value+=prob*(sum(v[i] for i in group if st[i])+optimum)
    return value

def main():
    premium=F(15,16)
    low_gain=3*a+premium-v[0]
    high_gain=7*(1-a)-premium
    assert min(low_gain,high_gain)>F(1,10) and premium<=1
    rows=[]
    for R in (F(3,4),F(3)):
        effort={ac:ex_ante(R,ac) for ac in product((0,1),repeat=2)}
        assert max(effort,key=effort.get)==(1,1)
        for st in product((0,1),repeat=2):
            opts=choices(st,R)
            best=[x for x in opts if x[0]==max(y[0] for y in opts)]
            assert len(best)==1
            _,d,cur,follow=best[0]
            if R==F(3,4):
                for group in ((0,),(1,),(0,1)):
                    os=choices(st,R,group)
                    assert all(x[1]==sum(st[i] for i in group) for x in os if x[0]==max(y[0] for y in os))
            rows.append(dict(outside=str(R),state=st,tickets=d,urgent=cur,jobs=follow,
                             unmet=sum(1 for i in (0,1) if not st[i] and f'urgent{i}' not in cur)))
    return dict(lottery_side_contract=dict(upfront=str(premium),first_gain=str(low_gain),
                                           second_gain=str(high_gain)),markets=rows)
if __name__=='__main__':print(json.dumps(main(),indent=2))
