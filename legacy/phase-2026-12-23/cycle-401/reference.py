"""Aggregate-data audit. No person-level histories or new human labels are imputed."""
from fractions import Fraction as F
from math import comb
from itertools import product
from scipy.optimize import linprog
from scipy.stats import beta
import json
a,b=F(12,16),F(2,17)
# Conditional two-sided Fisher test, hypergeometric enumeration.
den=comb(33,16)
mass={k:F(comb(14,k)*comb(19,16-k),den) for k in range(15)}
assert sum(mass.values())==1
p=sum(v for v in mass.values() if v<=mass[12])
# Two one-sided 97.5% bounds give a simultaneous >=95% lower bound on the gap.
lower=beta.ppf(.025,12,5)-beta.ppf(.975,3,15)
# Minimize maximum surrogate error over all joint laws with ONE latent reference.
def verify(p0,p1):
    states=list(product((0,1),repeat=3))
    fit=linprog([0]*8+[1],A_eq=[[1]*8+[0],[x for x,y,z in states]+[0],[y for x,y,z in states]+[0]],
                b_eq=[1,p0,p1],A_ub=[[int(x!=z) for x,y,z in states]+[-1],
                                     [int(y!=z) for x,y,z in states]+[-1]],b_ub=[0,0])
    assert fit.success and abs(fit.fun-abs(p0-p1)/2)<1e-9
    return str(F(fit.fun).limit_denominator(10000))
final=[verify(float(F(9,16)),n/17) for n in range(3)]
res=dict(ever_difference=str(a-b),fisher_two_sided=float(p),minimax_ever=verify(float(a),float(b)),
         sampling_lower_gap=float(lower),sampling_lower_minimax=max(0,float(lower))/2,
         final_minimax_by_unknown_one_way_final_count=final)
print(json.dumps(res,indent=2))
