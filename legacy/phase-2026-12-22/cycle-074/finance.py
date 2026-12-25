"""Sequential reports with voluntary coverage, private costs and a retained spot desk."""
from fractions import Fraction as F
from itertools import product
from scipy.optimize import linprog
import json

V=(2,6)
K=(0,1,3,5)
# The first four tables are probabilities and all-in payments. Early premium is
# returned if the seller abandons; the buyer forfeits it on its own late exit.
N=34
def unit(i):
    return {i:F(1)}
def add(*terms):
    out={}
    for weight,expr in terms:
        for i,a in expr.items():out[i]=out.get(i,0)+weight*a
    return out
def x(s,i,j):return unit(8*s+4*i+j)
def t(s,i,j):return unit(16+8*s+4*i+j)
def fee(s):return unit(32+s)
def solve(delta,weight=F(0),efficient=False,pooling=False,reprice=False,cap=6,visibility="public",outside_price=6,audit=None,lab_cost=None,lab_quality=F(1)):
    ps=(delta,1-delta)
    rows=[]; bounds=[]
    def le(expr,b=0):
        rows.append([F(expr.get(i,0)) for i in range(N)]);bounds.append(F(b))
    def buyer(s,i,r):
        return add(*[(F(1,4),add((V[i],x(s,r,j)),(-1,t(s,r,j)))) for j in range(4)])
    def expectation(p,func):return add((1-p,func(0)),(p,func(1)))
    def sell(s,j,h,lam):
        return expectation(ps[s],lambda i:add((1-lam,t(s,i,h)),(lam*V[i]-K[j],x(s,i,h))))
    for s,i,j in product(range(2),range(2),range(4)):
        z=x(s,i,j);le(z,1);le(add((-1,z)))
        if efficient:le(add(((1 if V[i]<=K[j] else -1),z)),0 if V[i]<=K[j] else -1)
        if pooling and s:
            for fn in (x,t):
                diff=add((1,fn(1,i,j)),(-1,fn(0,i,j)))
                le(diff);le(add((-1,diff)))
        # Endowments cover every payment regardless of whether dispatch occurs.
        le(t(s,i,j),12);le(add((-1,t(s,i,j))),8)
    for s in range(2):
        le(fee(s),cap);le(add((-1,fee(s))))
        if pooling and s:
            diff=add((1,fee(1)),(-1,fee(0)));le(diff);le(add((-1,diff)))
        for i in range(2):
            u=buyer(s,i,i)
            le(add((1,buyer(s,i,1-i)),(-1,u)))
            le(add((-1,fee(s)),(-1,u)),-max(0,V[i]-outside_price)) # exit after discovery, net utility -fee
        b=expectation(ps[s],lambda i:buyer(s,i,i))
        le(add((-1,b)),-ps[s]*(6-outside_price)) # exit before discovery
        le(add((1,expectation(ps[s],lambda i:buyer(1-s,i,i))),(-1,b)))
    if visibility not in ("public","hidden","free"):raise ValueError(visibility)
    # A probabilistic clue may leak the early menu even if the operator never sees it directly.
    accuracy = F(1) if visibility=="public" else F(1,2)
    if audit is not None:accuracy=audit
    if visibility!="free":
        for clue,j in product(range(2),range(4)):
            posterior=[accuracy if s==clue else 1-accuracy for s in range(2)]
            def given(h):return add(*[(posterior[s],sell(s,j,h,weight)) for s in range(2)])
            high=sum(w*p for w,p in zip(posterior,ps))
            # Porting the same slot to a posted-price cash desk returns its sale profit.
            outside=high*(outside_price-K[j])+weight*high*(6-outside_price)
            if reprice:outside=max(outside,2-K[j]+weight*4*high)
            le(add((-1,given(j))),-max(0,outside))
            for h in range(4):
                if h!=j:le(add((1,given(h)),(-1,given(j))))
    if lab_cost is not None:
        assert visibility=="hidden" and audit is None
        # The agent chooses after observing its own cost, before reporting to the desk.
        # Each lab outcome permits a different report or irrevocable return to the copy.
        for j in range(4):
            truth=add(*[(F(1,2),sell(s,j,j,weight)) for s in range(2)])
            for actions in product(range(5),repeat=2):
                margin=F(0);terms=[]
                for clue,h in enumerate(actions):
                    for s in range(2):
                        w=(lab_quality if clue==s else 1-lab_quality)/2
                        if h<4:terms.append((w,sell(s,j,h,weight)))
                        else:margin+=w*ps[s]*(outside_price-K[j]+weight*(6-outside_price))
                le(add(*terms,(-1,truth)),lab_cost-margin)
    revenue=add(*[(F(1,8),sell(s,j,j,0)) for s,j in product(range(2),range(4))])
    c=[-F(revenue.get(i,0)) for i in range(N)]
    sol=linprog(list(map(float,c)),A_ub=rows,b_ub=bounds,bounds=(None,None),method='highs')
    def rat(v):return F(float(v)).limit_denominator(10**7)
    if not sol.success:
        assert sol.status==2
        # Farkas witness: a nonnegative combination gives zero on the left and -1 on the right.
        witness=linprog([0]*len(rows),A_eq=[*zip(*rows),bounds],b_eq=[0]*N+[-1],method='highs')
        assert witness.success
        w=list(map(rat,witness.x))
        assert min(w)>=0 and all(sum(a*b for a,b in zip(w,col))==0 for col in zip(*rows))
        assert sum(a*b for a,b in zip(w,bounds))==-1
        return dict(status='infeasible, exact Farkas witness')
    z=list(map(rat,sol.x)); dual=list(map(rat,sol.ineqlin.marginals))
    def dot(a,b):return sum(p*q for p,q in zip(a,b))
    assert all(dot(r,z)<=b for r,b in zip(rows,bounds)) and max(dual)<=0
    assert all(dot(dual,col)==ci for col,ci in zip(zip(*rows),c))
    assert dot(bounds,dual)==dot(c,z)
    surplus=sum((ps[s] if i else 1-ps[s])*(V[i]-K[j])*z[8*s+4*i+j]/8
                for s,i,j in product(range(2),range(2),range(4)))
    lost=sum((ps[s] if i else 1-ps[s])*(1-z[8*s+4*i+j])/8
                for s,i,j in product(range(2),range(2),range(4)) if V[i]>K[j])
    # Smallest upfront fees implementing the same all-in payments and exit rights.
    def eval_(expr):return sum(a*z[i] for i,a in expr.items())
    minima=[max(0,*[max(0,V[i]-outside_price)-eval_(buyer(s,i,i)) for i in range(2)]) for s in range(2)]
    return dict(cash=-dot(c,z),surplus=surplus,missed=lost,minimum_fees=minima,
                probabilities=z[:16],all_in_payments=z[16:32],status='exact primal and dual')
if __name__=='__main__':
    result=[]
    for d in (F(1,8),F(5,16),F(1,3),F(3,8),F(1,2)):
        for lam,eff,pool in ((0,False,False),(0,False,True),(0,True,True),(F(1,2),True,False),(1,False,False)):
            result.append(dict(delta=d,weight=lam,efficient=eff,pool=pool,result=solve(d,lam,eff,pool)))
    print(json.dumps(result,indent=2,default=str))
