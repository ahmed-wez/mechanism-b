"""Sharp indistinguishability at finite public risk settings; binary offer and science replay."""
from fractions import Fraction as F
from itertools import product
from collections import defaultdict
from pathlib import Path
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-169'))
import selection as lab
hworld,h=lab.result(lab.human,1,0)
pworld,p=lab.result(lab.cash,1,0)
assert h[0]==F(7,2) and p[0]==4
def observe(q,thresholds):
    # Tolerance drawn before the public offer. Draw the realized rule after the entry decision.
    law=defaultdict(F)
    for limit in thresholds:
        for i in range(4):
            for name,prob,world in [('faithful',1-q,hworld),('cash',q,pworld)]:
                if not prob:continue
                if q<=limit:
                    owner,recipient,success,decoded,action=world[i]
                    key=(True,name,i,decoded,action,owner,recipient)
                else:
                    key=(False,'outside',i,None,None,1,0)
                law[key]+=prob/F(4*len(thresholds))
    assert sum(law.values())==1
    return dict(law)
def mean(law):return sum(k[-2]*v for k,v in law.items())
offers=[F(0),F(1,8),F(1,4),F(1,2),F(1)]
strict=(F(0),F(1))
tolerant=(min(q for q in offers if q)/2,F(1))
for q in offers:assert observe(q,strict)==observe(q,tolerant)
witness=tolerant[0]
# Closed-form expectations compared with every executable world at and around both discontinuities.
for thresholds,q in product((strict,tolerant),sorted(set(offers+[witness,witness/2,witness*F(3,2)]))):
    rate=F(sum(q<=u for u in thresholds),len(thresholds))
    assert mean(observe(q,thresholds))==1+rate*(h[0]+q*(p[0]-h[0])-1)
positive=max(mean(observe(F(1),strict)),mean(observe(witness,tolerant)))
atlogger=observe(F(1,2),strict)
conditional_mass=sum(v for k,v in atlogger.items() if k[1]=='cash')
cash_if_admitted=sum(k[-2]*v for k,v in atlogger.items() if k[1]=='cash')/conditional_mass
print(json.dumps(dict(offers=[str(q) for q in offers],logged_returns=[str(mean(observe(q,strict))) for q in offers],
                     witness=str(witness),unmeasured_returns=[str(mean(observe(witness,w))) for w in (strict,tolerant)],
                     always_faithful=str(h[0]),private_suprema=[str(mean(observe(F(1),strict))),str(positive)],
                     observed_conditional_cash=str(cash_if_admitted),
                     cash_public_return=str(mean(observe(F(1),strict)))),indent=2))
