"""Transfer to opposing critiques. Compare actual next displays to browsing from the same anchor."""
from study import *
import numpy as np
n=max(codes)+1
attr=np.zeros((n, max(map(int,D['features']))+1))
for i,v in codes.items():attr[i,v]=1
def contrasts(c,period):
    base=defaultdict(Counter);cmd=defaultdict(Counter)
    for q,a,k,b,m in events:
        if period(q) and k in ('L',c):(base if k=='L' else cmd)[a][b]+=m
    weights=np.zeros(n);N=0
    for a,counts in cmd.items():
        if not base[a]:continue
        mass=sum(counts.values());N+=mass
        for b,m in counts.items():weights[b]+=m
        for b,m in base[a].items():weights[b]-=m*mass/sum(base[a].values())
    return weights/N,N
def method(c):
    X=attr.copy();names=[str(j) for j in range(X.shape[1])]
    # One learned ordinal representation per family, normalized to [0,1].
    for axis in families:
        order=fit(rows(c,early),axis);scores=np.array([order.index(value(i,axis))/(len(order)-1) if value(i,axis) in order else .5 for i in range(n)])
        X=np.column_stack([X,scores]);names.append(axis)
    u,_=contrasts(c,early);v,_=contrasts(c,middle);h,N=contrasts(c,late)
    orientation=np.where(u@X>=0,1,-1)
    j=int(np.argmax((v@X)*orientation))
    # Serialize the chosen scientific contrast and apply it to a disjoint time block.
    packet=json.loads(json.dumps(dict(name=names[j],sign=int(orientation[j]),scores=(X[:,j]*orientation[j]).tolist())))
    return dict(criterion=packet['name'],direction=packet['sign'],description=D['features'].get(packet['name'],packet['name']),
                effect=float(h@packet['scores']),matched=N,parent_price_contrast=float(h@X[:,names.index('price')]*orientation[names.index('price')]))
if __name__=='__main__':print(json.dumps({c:method(c) for c in 'MNPQRS'},indent=1))
