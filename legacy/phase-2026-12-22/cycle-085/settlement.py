"""Cutting-plane LP with exact verification of the rational upper and lower certificates."""
from commitment import F,MAPS,solve
from scipy.optimize import linprog
import json
def design(audit):
    maps=(MAPS[0],); price=F(1,4)
    target=solve(maps,price,None,audit,detail=True)
    constraints=[]; bounds=[]
    # Loss_j <= cap; then deviations require (P_target - P_dev) . loss <= base_target - base_dev.
    for j in range(5):
        constraints.append(tuple(F(int(i==j)) for i in range(5))+(F(-1),)); bounds.append(F(0))
    for iteration in range(100):
        r=linprog([0]*5+[1],A_ub=constraints,b_ub=bounds,bounds=(0,None),method='highs')
        if r.status==2 and audit=="absent":
            savings=price*target[4]+target[5]
            assert savings>0
            return dict(audit=audit,cap=None,blind_volume_mimic_saving=str(savings))
        assert r.success,r.message
        rational=lambda x:F(float(x)).limit_denominator(100000)
        solution=tuple(map(rational,r.x)); losses=solution[:5]
        v=solve(maps,price,0,audit,losses=losses,detail=True)
        gap=v[0]-target[0]-sum((a-b)*l for a,b,l in zip(v[6:],target[6:],losses))
        if gap==0:
            dual=tuple(map(rational,r.ineqlin.marginals))
            assert all(y<=0 for y in dual)
            assert all(sum(y*a[i] for y,a in zip(dual,constraints))<=int(i==5) for i in range(6))
            assert sum(y*b for y,b in zip(dual,bounds))==solution[-1]
            assert max(losses)<=solution[-1] and min(losses)>=0
            return dict(audit=audit,cap=str(solution[-1]),losses=list(map(str,losses)),
                exposed_at_tie=str(v[2]),target_event_prob=list(map(str,target[6:])),
                target_net=str(target[0]-sum(x*y for x,y in zip(target[6:],losses))),
                dual=[dict(row=list(map(str,a)),rhs=str(b),multiplier=str(y)) for a,b,y in zip(constraints,bounds,dual) if y])
        assert gap>0
        constraints.append(tuple(a-b for a,b in zip(target[6:],v[6:]))+(F(0),))
        bounds.append(target[0]-v[0])
    raise AssertionError('no convergence')
if __name__=='__main__': print(json.dumps([design(a) for a in ['both','one_issued','one_fixed','absent']],indent=2))
