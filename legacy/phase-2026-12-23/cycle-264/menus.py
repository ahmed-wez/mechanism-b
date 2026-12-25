"""Aggregate-data identification audit using Tables 1 and 2 of Gawn & Innes."""
from fractions import Fraction as F
from itertools import permutations,product
import json
import numpy as np
from scipy.optimize import linprog
from scipy.stats import fisher_exact,beta

# L is a direct lottery, D implements the matched person's decision.
menus=['LG','LGD','SLD']
counts=[[20,28],[17,14,13],[21,22,5]]
frequencies=[np.array(v)/sum(v) for v in counts]
profiles=list(product(*menus))
stable=set()
for order in permutations('SLGD'):
    if min(order.index('S'),order.index('G'))<order.index('L')<max(order.index('S'),order.index('G')):
        stable.add(tuple(min(menu,key=order.index) for menu in menus))
inconsistent=np.array([p not in stable for p in profiles],dtype=float)
A=np.array([[p[t]==a for p in profiles] for t,m in enumerate(menus) for a in m],dtype=float)
def solve(c,extra=None):
    eq=A if extra is None else np.vstack([A,inconsistent])
    b=np.concatenate(frequencies)
    if extra is not None:
        b=np.r_[b,extra]
    sol=linprog(c,A_eq=eq,b_eq=b)
    assert sol.success and np.max(abs(eq@sol.x-b))<1e-8
    return sol

best=solve(inconsistent)
two_arm=F(22,48)-F(14,44)
lower=two_arm+F(21,48)-F(20,48)
# Hand certificate on each response profile, separate from the LP solver.
for prof,violation in zip(profiles,inconsistent):
    y=int(prof[2] in 'SL')-int(prof[0]=='L')-int(prof[1]=='G')
    assert y<=violation
alpha=.05/3
conservative=max(0.,beta.ppf(alpha,43,6)-beta.ppf(1-alpha,21,28)-beta.ppf(1-alpha,15,30))
assert abs(best.fun-float(lower))<1e-10
cross=np.array([v[0]=='L' and v[2]=='D' for v in profiles],dtype=float)
def bounds(extra):
    return [solve(cross,extra).fun,-solve(-cross,extra).fun]

# Use q=1/2 only for an illustration of the distinction between joint lotteries.
# Conditional on q, direct randomization is independent of the paired delegate.
def coupling(q):
    joint=np.array([[1-q,0],[0,q]])
    independent=np.outer([1-q,q],[1-q,q])
    assert np.allclose(joint.sum(axis=0),independent.sum(axis=0))
    assert np.allclose(joint.sum(axis=1),independent.sum(axis=1))
    tv=abs(independent-joint).sum()/2
    assert np.isclose(tv,2*q*(1-q))
    return tv

def check_information():
    # Each pair is (signal mass, posterior probability of the matched B decision).
    checks=[]
    for mass,post in [([1],[.4]),([.6,.4],[0,1]),([.3,.4,.3],[.1,.5,.9])]:
        mass=np.array(mass)
        post=np.array(post)
        q=mass@post
        sol=linprog(mass*(1-2*post),A_eq=[mass],b_eq=[q],bounds=(0,1))
        assert sol.success
        left=q
        captured=0.
        for j in np.argsort(-post):
            used=min(left,mass[j])
            captured+=used*post[j]
            left-=used
        error=2*(q-captured)
        assert np.isclose(q+sol.fun,error)
        checks.append(dict(q=float(q),matched_marginal_error=float(error),
                           unrestricted_error=float(mass@np.minimum(post,1-post))))
    return checks

print(json.dumps(dict(menus=menus,counts=counts,stable_profiles=sorted(map(''.join,stable)),
    minimum_inconsistent_mass=best.fun,lower_bound_fraction=str(lower),two_arm_bound=str(two_arm),conservative_95_lower=conservative,
    feasible_type_mixture={''.join(p):v for p,v in zip(profiles,best.x) if v>1e-10},
    selfish_baseline_and_generous_delegation=bounds(None),
    same_at_minimum_inconsistency=bounds(best.fun),
    fisher_directional=float(fisher_exact([[22,26],[14,30]],alternative='greater').pvalue),
    fisher_delegation_two_sided=float(fisher_exact([[13,31],[5,43]]).pvalue),
    information_controls=check_information(),illustration_joint_tv=coupling(.5)),indent=2))
