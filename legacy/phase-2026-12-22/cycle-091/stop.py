"""An observable, sequential opt-in process with endogenous inference from refusals."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import comb
import json
from reports import N,HIGH,LOW
def sequential(types,price=(2,3)):
    high=0; trace=[]
    for i,theta in enumerate(types):
        worst_next=high+1+F(N-i-1,2)
        if price[1]*worst_next>price[0]*N:break
        high+=theta; trace.append(theta)
    return high,tuple(trace)
def replay():
    groups={}
    for types in product((0,1),repeat=N):
        served,tr=sequential(types)
        n,k=groups.get(tr,(0,0))
        groups[tr]=n+1,k+sum(types)
    total=2**N
    for tr,(n,k) in groups.items():
        assert 3*k<=2*N*n
    return dict(useful_claims=str(sum(F(n*sum(tr),total) for tr,(n,k) in groups.items())),
        inquiries=str(sum(F(n*len(tr),total) for tr,(n,k) in groups.items())),
        chance_stop=str(sum(F(n,total) for tr,(n,k) in groups.items() if len(tr)<N)),
        boundary_unknown=str(sum(F(n*(N-len(tr)),total) for tr,(n,k) in groups.items())),
        trace_count=len(groups))
def full():
    loss=sum(F(comb(N,k),2**N)*k for k in range(N+1) if 3*k>2*N)
    return str(HIGH*F(N,2)-loss),str(loss)
def collude():
    a=[1]*N;b=[0]+[1]*(N-1)
    h1,tr1=sequential(a);h2,tr2=sequential(b)
    assert h2>h1
    return dict(truthful_claims=h1,coordinated_claims=h2,extra_surplus=str((h2-h1)*HIGH))
if __name__=='__main__':print(json.dumps(dict(public_stop=replay(),full_reporting=full(),coalition=collude()),indent=2))
