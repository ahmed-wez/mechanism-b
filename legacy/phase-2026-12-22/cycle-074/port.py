"""Optimize regular dispatch and strategic use of the terminal cash desk on the equilibrium path."""
from fractions import Fraction as F
from itertools import product
from verification import certify
import json
V=(2,6); K=(0,1,3,5)
def run(d,lam,limit=12,deposit=6,ports=(2,6),bond=0,pool=False,minimum_payment=None):
    # Actions 0/1 are regular instructions. Each further action cancels, returns
    # the deposit and offers a real terminal price. Clients can decline that offer.
    actions=tuple(range(2+len(ports)))
    n=16*(len(actions)+2)
    def c(v):return {n:F(v)}
    def var(j):return {j:F(1)}
    def mix(*terms):
        out={}
        for w,e in terms:
            for j,v in e.items():out[j]=out.get(j,0)+w*v
        return out
    def avg(q,fn):return mix((1-q,fn(0)),(q,fn(1)))
    def prob(s,i,j,a):return var(a*16+s*8+i*4+j)
    def paid(s,i,j,a):return var((len(actions)+a)*16+s*8+i*4+j)
    rows=[];rhs=[]
    def le(e):rows.append([e.get(j,0) for j in range(n)]);rhs.append(-e.get(n,0))
    for s,i,j in product(range(2),range(2),range(4)):
        total=mix(*[(1,prob(s,i,j,a)) for a in actions],(-1,c(1)));le(total);le(mix((-1,total)))
        for a in actions:
            z=prob(s,i,j,a);le(mix((-1,z)))
            if pool and s:
                diff=mix((1,z),(-1,prob(0,i,j,a)));le(diff);le(mix((-1,diff)))
            if a<2:
                t=paid(s,i,j,a)
                le(mix((1,t),(-limit,z)));le(mix((-1,t),((-limit if minimum_payment is None else minimum_payment),z)))
                if pool and s:
                    diff=mix((1,t),(-1,paid(0,i,j,a)));le(diff);le(mix((-1,diff)))
    ps=(d,1-d)
    def buyer(s,i,r,exit_flags=(0,0)):
        terms=[]
        for j,a in product(range(4),actions):
            z=prob(s,r,j,a)
            if a>=2:pay=mix((max(0,V[i]-ports[a-2]),z))
            elif exit_flags[a]:pay=mix((-deposit,z))
            else:pay=mix((V[i]*a,z),(-1,paid(s,r,j,a)))
            terms.append((F(1,4),pay))
        return mix(*terms)
    for s in range(2):
        early=avg(ps[s],lambda i:buyer(s,i,i))
        le(mix((-1,early)));le(mix((1,avg(ps[s],lambda i:buyer(1-s,i,i))),(-1,early)))
        for i,r,ex in product(range(2),range(2),product(range(2),repeat=2)):
            le(mix((1,buyer(s,i,r,ex)),(-1,buyer(s,i,i))))
    def seller(j,h,a,mode,weight):
        terms=[]
        for s,i in product(range(2),repeat=2):
            z=prob(s,i,h,a);w=(ps[s] if i else 1-ps[s])/2
            if mode=='follow' and a<2:
                term=mix((1-weight,paid(s,i,h,a)),((weight*V[i]-K[j])*a,z))
            elif mode=='leave':term=mix((-bond,z))
            else:
                price=ports[a-2] if mode=='follow' else mode
                term=mix((int(V[i]>=price)*(price-K[j]+weight*(V[i]-price))-bond,z))
            terms.append((w,term))
        return mix(*terms)
    def obey(j,w):return mix(*[(1,seller(j,j,a,'follow',w)) for a in actions])
    ext=16*len(actions)
    for r in rows:r.extend([0]*ext)
    def constraint(e,b):
        rows.append([e.get(i,0) for i in range(n)]+[b.get(i,0) for i in range(ext)])
        rhs.append(-e.get(n,0))
    for j,h in product(range(4),repeat=2):
        ids={}
        for a in actions:
            pos=len(actions)*(4*j+h)+a;ids[pos]=1
            for mode in ('follow','leave',*ports):
                constraint(seller(j,h,a,mode,lam),{pos:-1})
        constraint(mix((-1,obey(j,lam))),ids)
    revenue=mix(*[(F(1,4),obey(j,0)) for j in range(4)])
    obj=[-revenue.get(i,0) for i in range(n)]+[0]*ext
    result=certify(rows,rhs,obj)
    if result is None:return dict(status='infeasible')
    z,minimum=result
    constraint(mix((-1,revenue),(1,c(-minimum))),{})
    frequency=mix(*[((ps[s] if i else 1-ps[s])/8,prob(s,i,j,a))
                     for s,i,j,a in product(range(2),range(2),range(4),actions) if a>=2])
    secondary=certify(rows,rhs,[frequency.get(i,0) for i in range(n)]+[0]*ext)
    z,min_frequency=secondary
    phys=miss=port=F(0)
    for s,i,j,a in product(range(2),range(2),range(4),actions):
        w=(ps[s] if i else 1-ps[s])*z[a*16+s*8+i*4+j]/8
        served=a if a<2 else int(V[i]>=ports[a-2])
        phys+=w*served*(V[i]-K[j]);miss+=w*(1-served)*int(V[i]>K[j]);port+=w*(a>=2)
    assert port==min_frequency
    return dict(cash=-minimum,surplus=phys,missed=miss,returned_to_copy=port,
                probabilities=z[:16*len(actions)],payment_mass=z[16*len(actions):n])
if __name__=='__main__':
    out=[]
    for lam,menu in ((0,(6,)),(0,(2,6)),(F(1,4),(2,6)),(1,(2,6))):
        out.append(dict(weight=lam,quotes=menu,result=run(F(7,16),lam,ports=menu)))
    print(json.dumps(out,indent=2,default=str))
