"""Two-sided late exit after a private clearing desk recommends a real dispatch."""
from fractions import Fraction as F
from itertools import product
from scipy.optimize import linprog
import json

V=(2,6); K=(0,1,3,5)
def run(d,lam,expose=False,efficient=False,bond=0,reprice=False,pool=False,deposit=6,minimum=-8,maximum=12):
    # Affine forms include a constant in column 50. D is seller security, repaid on compliance.
    n=50
    def c(v):return {n:F(v)}
    def var(i):return {i:F(1)}
    def mix(*terms):
        r={}
        for w,a in terms:
            for k,v in a.items():r[k]=r.get(k,0)+w*v
        return r
    rows=[];rhs=[]
    def le(expr):
        rows.append([expr.get(i,0) for i in range(n)]);rhs.append(-expr.get(n,0))
    def idx(s,i,j):return 8*s+4*i+j
    def z(s,i,j,a):
        x=var(idx(s,i,j))
        return x if a else mix((1,c(1)),(-1,x))
    def money(s,i,j,a):return var(16+16*a+idx(s,i,j))
    def fee(s):return var(48+s)
    def avg(q,fn):return mix((1-q,fn(0)),(q,fn(1)))
    def buys(s,i,r,exits):
        # Buyer cannot condition final refusal on k, which the clearing desk keeps private.
        # A product fee*exit-probability would be nonlinear. Use a fixed refundable-deposit
        # schedule: same irreversible enrollment premium P in all branches, outside payoff -P.
        return mix(*[(F(1,4),mix((-P,z(s,r,j,a))) if exits[a] else
                      mix((V[i]*a,z(s,r,j,a)),(-1,money(s,r,j,a))))
                     for j,a in product(range(4),range(2))])
    # A common deposit of 6, with contractual rebates at settlement, relaxes every lower
    # deposit in this model. It cannot create revenue without satisfying early participation.
    P=F(deposit)
    ps=(d,1-d)
    for s,i,j,a in product(range(2),range(2),range(4),range(2)):
        prob=z(s,i,j,a); m=money(s,i,j,a)
        le(mix((-1,prob)));le(mix((1,m),(-maximum,prob)));le(mix((-1,m),(minimum,prob)))
        if pool and s:
            for expr in (mix((1,prob),(-1,z(0,i,j,a))),mix((1,m),(-1,money(0,i,j,a)))):
                le(expr);le(mix((-1,expr)))
        if efficient and a!=int(V[i]>K[j]):le(prob)
    for s in range(2):
        # Dormant fee coordinates are pinned; all-in payments include the original deposit.
        le(fee(s));le(mix((-1,fee(s))))
        def u(i):return buys(s,i,i,(0,0))
        early=avg(ps[s],u);le(mix((-1,early)))
        le(mix((1,avg(ps[s],lambda i:buys(1-s,i,i,(0,0)))),(-1,early)))
        for i,r,acts in product(range(2),range(2),product(range(2),repeat=2)):
            le(mix((1,buys(s,i,r,acts)),(-1,u(i))))
    # Unobservable true enrollment class. The supplier sees recommendation a, and,
    # only for the transparency stress test, the buyer's final report i as well.
    def sliver(j,h,a,tag=None,alternative=0):
        pieces=[]
        for s,i in product(range(2),range(2)):
            if tag is not None and tag!=i:continue
            w=(ps[s] if i else 1-ps[s])/2
            prob=z(s,i,h,a)
            if not alternative:
                term=mix((1-lam,money(s,i,h,a)),(lam*V[i]*a-K[j]*a,prob))
            else:
                price=(6,2)[alternative-1]
                sale=int(V[i]>=price)
                # On refusal the original buyer is made whole on its deposit. A posted bond
                # is lost to an independent holder, outside both parties' utility.
                term=mix((sale*(price-K[j]+lam*(V[i]-price))-bond,prob))
            pieces.append((w,term))
        return mix(*pieces)
    # Auxiliary variables e bound each conditional branch's best report-following or
    # refusal payoff. Summing the maxima covers every contingent deviation exactly.
    keys={}
    inequalities=[]
    for j,h in product(range(4),repeat=2):
        truth=mix(*[(1,sliver(j,j,a)) for a in range(2)])
        these=[]
        for tag,a in product(range(2) if expose else (None,),range(2)):
            pos=len(keys);keys[j,h,tag,a]=pos;these.append(pos)
            for opt in ((0,1,2) if reprice else (0,1)):
                inequalities.append((sliver(j,h,a,tag,opt),{pos:-1}))
        inequalities.append((mix((-1,truth)),{pos:1 for pos in these}))
    ext=len(keys)
    for row in rows:row.extend([0]*ext)
    for expr,aux in inequalities:
        rows.append([expr.get(i,0) for i in range(n)]+[aux.get(i,0) for i in range(ext)])
        rhs.append(-expr.get(n,0))
    profit=mix(*[((ps[s] if i else 1-ps[s])/8,mix((1,money(s,i,j,a)),(-K[j]*a,z(s,i,j,a))))
                 for s,i,j,a in product(range(2),range(2),range(4),range(2))])
    obj=[-profit.get(i,0) for i in range(n)]+[0]*ext
    from verification import certify
    certificate=certify(rows,rhs,obj)
    if certificate is None:return dict(status='exactly infeasible')
    v,minimum_value=certificate
    cash=profit.get(n,0)-minimum_value
    surplus=sum((ps[s] if i else 1-ps[s])*(V[i]-K[j])*v[idx(s,i,j)]/8
                for s,i,j in product(range(2),range(2),range(4)))
    return dict(status='exact primal and dual',cash=cash,surplus=surplus,
                allocation=v[:16],payment_mass_no_dispatch=v[16:32],payment_mass_dispatch=v[32:48])
if __name__=='__main__':
    out=[]
    for exposed,lam,bond in ((True,0,0),(True,F(1,4),0),(True,1,0),
                                (False,0,0),(False,F(1,4),0),(False,1,0),
                                (False,0,F(1,4)),(False,0,1),(True,0,1)):
        out.append(dict(exposed=exposed,weight=lam,bond=bond,result=run(F(7,16),lam,exposed,bond=bond)))
    print(json.dumps(out,indent=2,default=str))
