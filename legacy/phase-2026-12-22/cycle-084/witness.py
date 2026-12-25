"""Exactly one omitted port, or no omission; price an independently latched contact."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
import json
from expiry import MAPS,outcomes,plan
def study(fee):
    totals=[F(0)]*4
    for old,flag in product(range(8),[1,2,4]):
        # Equal likelihood clean or omitted, split omitted mass between two ports.
        hypotheses=[(flag,F(1,2))]+[(flag|e,F(1,4)) for e in (1,2,4) if e!=flag]
        options=[]
        for audit in ('none','count',1,2,4):
            groups={}
            for actual,prob in hypotheses:
                signal=None if audit=='none' else (actual.bit_count() if audit=='count' else bool(actual&audit))
                group=groups.setdefault(signal,Counter())
                states=outcomes((MAPS[0],),old,actual)
                for s,w in states.items():group[s]+=prob*F(w,sum(states.values()))
            net=service=calls=F(0)
            for group in groups.values():
                p=sum(group.values()); v,u,op,acts=plan(group)
                net+=p*v; service+=p*u; calls+=p*(op is not None)
            options.append((net-fee*(audit!='none'),service,calls,audit))
        best=max(options,key=lambda r:(r[0],r[3]=='none',r[1]))
        for i,x in enumerate([*best[:3],int(best[3]!='none')]):totals[i]+=x
    return [str(v/24) for v in totals]
print(json.dumps({str(p):study(p) for p in (F(0),F(1,4),F(1),F(9))},indent=2))
