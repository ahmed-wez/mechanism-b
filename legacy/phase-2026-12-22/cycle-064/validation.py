"""Check a common maximizing bundle at all corners, then transfer the decoder."""
from fractions import Fraction as F
from itertools import product,combinations
from math import prod
import json
from diagnostic import frontier,names,test
from market import prior,a
from founder import probs,states

def main():
    bounds=[[[F(x) for x in pair] for pair in row] for row in prior['value_bounds']]
    box=[bounds[i][0] for i in range(2)]+[bounds[i][1] for i in range(2)]
    box += [tuple(a*x+(1-a)*y for x,y in zip(row[3],row[4])) for row in bounds]
    k=[b[2][1]*rate for b,rate in zip(bounds,(F(3,4),F(1,2)))]
    combined=[{},{}];min_margin=F(10);net_margin=F(10)
    for M in (0,1):
        base={st:frontier(st,121,M) for st in states}
        # The omitted current resale proceeds are determined by the receipt.
        canonical={st:max(actions,key=actions.get) for st,actions in base.items()}
        nominal=[b[0] for b in box]
        union={st:set() for st in states}
        for vals in product(*box):
            best={}
            for st,actions in base.items():
                values={}
                for ob,z in actions.items():
                    ex,l,h,e,lo,hi=ob
                    coeff=(int(not st[0] and lo>0),int(not st[1] and hi>0),
                           int(lo>int(not st[0])),int(hi>int(not st[1])),l,h)
                    values[ob]=F(z,64)+sum(q*(y-x) for q,y,x in zip(coeff,vals,nominal))
                best[st]=max(values.values())
                assert values[canonical[st]]==best[st]
                union[st].update(ob for ob,z in values.items() if best[st]-z<=F(1,10))
            welfare={}
            for acts in states:
                u=-sum(k[i]*acts[i] for i in range(2))
                for z,p in probs.items():
                    st=tuple(x*y for x,y in zip(acts,z))
                    u+=p*(best[st]+sum(vals[i]*st[i] for i in range(2)))
                welfare[acts]=u
            margin=welfare[(1,1)]-max(u for acts,u in welfare.items() if acts!=(1,1))
            min_margin=min(min_margin,margin)
            for acts,u in welfare.items():
                if acts!=(1,1):
                    change=1-prod(1-rate for rate,active in zip((F(3,4),F(1,2)),acts) if not active)
                    net_margin=min(net_margin,welfare[(1,1)]-u-change/10)
        combined[M]=union
    certificate=[]
    for count in range(1,5):
        for fields in combinations(range(4),count): # no named current receipt
            rule={}
            for union in combined:
                for st,obs in union.items():
                    for ob in obs:rule.setdefault(tuple(ob[i] for i in fields),set()).add(st[0])
            if all(len(v)==1 for v in rule.values()):
                certificate.append(dict(fields=[names[i] for i in fields],
                                        table={str(k):next(iter(v)) for k,v in rule.items()}))
        if certificate:break
    assert net_margin>0 and len(certificate)==1
    for union in combined:
        for st,obs in union.items():
            assert all((st[0] or ob[4]) and (st[1] or ob[5]) for ob in obs)
    return dict(min_effort_margin=str(min_margin),after_side_stakes=str(net_margin),valuation_corners=64,
                minimum_restricted_readout=certificate)
if __name__=='__main__':print(json.dumps(main(),indent=2))
