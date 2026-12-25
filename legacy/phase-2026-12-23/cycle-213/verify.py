"""Independent LP over named inspections and arbitrary named contribution subsets."""
from itertools import combinations
from math import comb
from pathlib import Path
import json
import numpy as np
from scipy.optimize import linprog
p=Path(__file__).parent
out=json.loads((p/'results.json').read_text())
named={}
for m in (1,2):
    probes=list(combinations(range(10),m))
    # Column is an inspection result: probe identity and vector of observed bits.
    n=len(probes)*(1<<m)
    likelihood=np.zeros((1023,n))
    for w in range(1,1024):
        for j,S in enumerate(probes):
            bits=sum(((w>>i)&1)<<k for k,i in enumerate(S))
            likelihood[w-1,(j<<m)+bits]=1/len(probes)
    diff=likelihood[:-1]-likelihood[-1]
    rhs=np.array([w.bit_count()-10-.1 for w in range(1,1023)])
    lp=linprog(likelihood[-1],A_ub=11*diff,b_ub=rhs,bounds=(0,9),method='highs')
    assert lp.success
    named[m]=lp.fun
assert np.allclose(list(named.values()),[1,91/110])
# Enumerate best replies including exit (value zero).
def reply(values):
    return 1+int(np.argmax(values)) if max(values)>0 else 0
eff=np.arange(1,11)
B_joint=11*(1+eff/10)-eff
B_wage=13-12*eff
B_cond=121*eff/10-12*eff
assert [reply(v) for v in (B_joint,B_wage,B_cond)]==[10,1,10]
res=dict(named_probe_costs=named,one_inspection_joint=[108,12],
    retained_fixed_wage=[109,1],conditional_wage=[199,1],
    inferred_mean_b=8.9,inferred_mean_a=6.5)
assert round(out['observed']['mean_a'],1)==res['inferred_mean_a']
assert round(out['observed']['mean_b'],1)==res['inferred_mean_b']
assert round(out['observed']['A'],1)==91.4 and round(out['observed']['B'],1)==62.9
(p/'checks.json').write_text(json.dumps(res,indent=2)+'\n')
print(res)
