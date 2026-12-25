"""Expose the synthesized controller to an uncertified high-range response."""
import json
from itertools import product
from fractions import Fraction as F
from study import CAP,HERE,SCALES,SETPOINTS,signature,synthesize,observe
m=json.loads((HERE/'inheritance.json').read_text())
totals=dict(cases=0,diagnostic_violations=0,unsafe_services=0,safe_services=0,
            correctly_declined=0,missed_safe=0)
by_x={}
for vo,io in ((0,0),(1,-1),(-1,1)):
    group=[(v+vo,i+io,s) for v,i,s in product(SCALES,SCALES,m['slopes']) if v+i==3]
    for v,i in ((-3+vo,6+io),(6+vo,-3+io)):
        for target in SETPOINTS:
            plan=synthesize(group,lambda h:signature(h,target)+target<=CAP,CAP)[1]
            def voltage(x):
                return observe((v,i,0),x)*(2 if x>=4 else 1)
            totals['cases']+=1
            while plan[0]=='probe':
                _,x,c,lo,hi=plan
                value=voltage(x)
                if value*F(10)**x>1000:
                    totals['diagnostic_violations']+=1
                    break
                plan=hi if value>F(10)**c else lo
            else:
                safe=voltage(target)*F(10)**target<=1000
                key=('safe_services' if safe else 'unsafe_services') if plan[1] else ('missed_safe' if safe else 'correctly_declined')
                totals[key]+=1
                by_x.setdefault(target,set()).add(key)
assert sum(totals.values())==2*totals['cases']
print(json.dumps(totals,indent=2))
