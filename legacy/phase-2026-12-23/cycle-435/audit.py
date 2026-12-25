"""Cross-check arbitrary finite control tables and physical transducer behavior."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from math import comb
import json
import numpy as np
from scipy.optimize import linprog

rule=json.loads(Path(__file__).with_name('successor.json').read_text())
for m in range(5):
    rows=[]
    rhs=[]
    for a in (F(1,16),F(1,8)):
        # Table entries are output-one probabilities by live bit and control count.
        for x in (0,1):
            rows.append([float(comb(m,k)*a**k*(1-a)**(m-k)*(a if x!=z else 1-a))
                         for z in (0,1) for k in range(m+1)])
            rhs.append(.75 if x else .25)
    result=linprog(np.zeros(2*(m+1)),A_eq=rows,b_eq=rhs,bounds=(0,1),method='highs')
    assert result.status in (0,2) and result.success==(m==4)
    print('general stochastic table',m,result.success)
for x,upstream,a in product((0,1),(0,1),(F(1,16),F(1,8))):
    wrong=F(0)
    for bits in product((0,1),repeat=5):
        mass=a**sum(bits)*(1-a)**(5-sum(bits))
        y=(x^upstream^bits[0])^upstream
        controls=[(upstream^e)^upstream for e in bits[1:]]
        extra=F(rule['base'])+F(rule['extra'])*int(not any(controls))
        wrong+=mass*(extra if y==x else 1-extra)
    assert wrong==F(1,4)
print('arbitrary sign and control transcript replay passed for all eight cases')
# Reload the original sparse child; a common-mode sign survives every requested refresh.
parent=json.loads((Path(__file__).resolve().parent.parent/'cycle-434'/'on_demand.json').read_text())
r=F(parent['keep_probability'])
def probabilities(x):
    outcomes={}
    for y in product((0,1),repeat=3):
        chance=F(0)
        for sign in (0,1):
            conditional=F(1)
            for bit in y:
                conditional*=(r if bit==(x^sign) else 0)+(1-r)/2
            chance+=(F(1,10) if sign else F(9,10))*conditional
        outcomes[y]=chance
    return outcomes
lo,hi=probabilities(0),probabilities(1)
value=sum(max(F(0),hi[y]-12*lo[y]) for y in lo)/2
marginal=sum(lo[y] for y in lo if y[0])
assert value==0 and marginal==F(1,4)
print('inherited sparse compiler under failed refresh: marginal error, task value',marginal,value)
