"""Constraint generation for calendar and public request-contingent delivery prices."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from scipy.optimize import linprog
from math import lcm
import json
from continuation import contract
from dispatch import bid,viable
from bargain import tick_actions

def design(split):
    K=8 if split else 4
    mass=[F(4,5)**(1+i//(2 if split else 1))/(2 if split else 1) for i in range(K)]
    def policy(rate,new,required):
        u=lcm(80*20**3,*(r.denominator for r in rate))
        @lru_cache(None)
        def dp(t,a,b):
            if not t:
                if required and not viable(a,b):return None
                end=max(bid*(a+b),contract(3,a,b,16)-contract(3,0,0,16))
                return int(end*u),(0,)*K,1-viable(a,b)
            size=20**(t-1);V=bad=0;served=[0]*K
            for i,j in product(range(2),repeat=2):
                key=(4-t)*(2 if split else 1)+(int(i==j) if split else 0)
                best=None;choice=None
                for sale,h,n,x,y in tick_actions(a,b,i,j):
                    if required and not h:continue
                    z=dp(t-1,x,y)
                    if z is None:continue
                    earn=(3*u//4)*(h+n)+int(u*rate[key])*h+int(u*new)*n
                    v=sale*(u//80)*20*size+16*(earn*size+z[0])
                    breaches=4**(t-1) if not h else z[2]
                    score=(v,breaches)
                    if best is None or score>best:
                        best=score;choice=(z[1],h)
                if best is None:return None
                V+=best[0];bad+=best[1]
                for idx,count in enumerate(choice[0]):served[idx]+=16*count
                served[key]+=16*size*u*choice[1]
            assert V%4==0 and all(x%4==0 for x in served)
            return V//4,tuple(x//4 for x in served),bad
        v,arr,b=dp(4,2,2);scale=u*20**4
        return F(v,scale),[F(i,scale) for i in arr],b
    experiments=(F(0),F(1,4))
    target={n:policy([F(0)]*K,n,True)[0] for n in experiments}
    A=[];B=[];rate=[F(0)]*K
    for iteration in range(100):
        added=False
        for n in experiments:
            v,s,_=policy(rate,n,False)
            if v>target[n]+sum(a*b for a,b in zip(rate,mass)):
                slope=[m-y for m,y in zip(mass,s)]
                advantage=v-sum(a*b for a,b in zip(rate,s))-target[n]
                assert advantage>0
                A.append(slope);B.append(advantage);added=True
        if not added:break
        sol=linprog(list(map(float,mass)),A_ub=[[-float(y) for y in row] for row in A],
                    b_ub=[-float(x) for x in B],bounds=(0,None),method='highs')
        assert sol.success
        rate=[F(float(z)).limit_denominator(100000) for z in sol.x]
    else:raise AssertionError('separation did not finish')
    # Certify the numerical optimizer's lower bound using a rational dual certificate.
    y=[F(float(-x)).limit_denominator(100000) for x in sol.ineqlin.marginals]
    assert all(z>=0 for z in y)
    assert all(sum(row[i]*z for row,z in zip(A,y))<=mass[i] for i in range(K))
    lower=sum(x*z for x,z in zip(B,y))
    assert lower==sum(x*r for x,r in zip(mass,rate))
    strict=[q+F(1,1000) for q in rate]
    failures=[policy(strict,n,False)[2] for n in experiments]
    assert failures==[0,0]
    return dict(partition='date and same-grade request' if split else 'date',rates=list(map(str,rate)),
                minimum_expected_royalty=str(lower),constraints=len(A),worst_violating_histories_after_increment=failures,
                proof=[dict(missing=list(map(str,r)),gain=str(b),multiplier=str(z))
                       for r,b,z in zip(A,B,y) if z])
if __name__=='__main__':print(json.dumps([design(False),design(True)],indent=2))
