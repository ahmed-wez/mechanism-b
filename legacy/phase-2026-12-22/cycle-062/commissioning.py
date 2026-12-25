"""Finite-budget decision value of acquiring real endpoint evidence."""
from fractions import Fraction as F
import json

h,a=F(1,4),F(1,2)
D=12
tail=(1-h)**(D-1)
backup=F(61,64)
low=-F(1,64)
high=low+backup*tail
fee=F(1,128)
unit=F(1,64)

def solve(H,B,expiry,cash_fee,care):
    prior=(low+high)/2
    v=float(H*((max(0,cash_fee+care*low)+max(0,cash_fee+care*high))/2-max(0,cash_fee+care*prior)))
    # (i,j) = portable address depth now, and greatest previously witnessed
    # nonterminal depth at this particular immutable event. Even with an
    # expired address the strongest reset agent keeps all non-address facts.
    states=[(i,j) for j in range(D) for i in range(j+1)]
    prev={s:(0.,0.,0.) for s in states} # value, success probability, calls
    for _ in range(B):
        nxt={}
        for i,j in states:
            branches=[((1-float(a))*(1-expiry),prev[i,j]),
                      ((1-float(a))*expiry,prev[0,j])]
            if i<j:branches.append((float(a),prev[i+1,j]))
            elif i==D-1:branches.append((float(a),(v,1.,0.)))
            else:
                branches.extend([(float(a*h),prev[0,0]),(float(a*(1-h)),prev[i+1,j+1])])
            prob=sum(p*x[1] for p,x in branches)
            calls=1+sum(p*x[2] for p,x in branches)
            gain=v*prob-float(unit)*calls
            nxt[i,j]=(gain,prob,calls) if gain>1e-12 else (0.,0.,0.)
        prev=nxt
    return dict(future=H,calls_available=B,expiry=expiry,fee=str(cash_fee),care=care,
                perfect_value=v,from_start=prev[0,0],known_long_reset=prev[0,D-1],
                known_long_pointer=prev[D-1,D-1])

def main():
    # Exact completion bias for a one-pass contact protocol on capped lengths.
    mass=[h*(1-h)**(k-1) for k in range(1,D)]+[tail]
    naive=tail*a**D/sum(p*a**k for k,p in enumerate(mass,1))
    assert low+backup*naive<0<high
    rows=[solve(H,256,e,f,w) for H in (128,512,2048)
          for e in (0.,1.) for f,w in ((0,1),(fee,1),(fee,0))]
    return dict(endpoint_mass=str(tail),completed_case_mass=str(naive),
                true_gain=str(high),apparent_gain=str(low+backup*naive),policies=rows)
if __name__=='__main__':print(json.dumps(main(),indent=2))
