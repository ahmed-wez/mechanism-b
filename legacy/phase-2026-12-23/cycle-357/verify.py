"""Exact integer feasibility for the actual half-sum sensor, using rational arithmetic doubled."""
import json
from audit import *

def components(matrix):
    edges=[[] for _ in range(N)]
    for k,col in enumerate(matrix.T):
        taps=np.flatnonzero(col)
        u=taps[0];v=taps[-1]
        edges[u].append((v,k))
        if u!=v:edges[v].append((u,k))
    return edges

def feasible(image,c,edges):
    # z[v]=s[v]*t+b[v], where t and every inferred intensity must be integers.
    doubled=np.rint(2*image).astype(int)
    sign={};offset={}
    for start in range(N):
        if start in sign:continue
        lo,hi=0,c
        sign[start]=1;offset[start]=0;queue=[start]
        while queue:
            u=queue.pop()
            for v,k in edges[u]:
                sv=-sign[u];bv=doubled[k]-offset[u]
                if v not in sign:
                    sign[v]=sv;offset[v]=bv;queue.append(v)
                    lower,upper=(-bv,c-bv) if sv==1 else (bv-c,bv)
                    lo=max(lo,lower);hi=min(hi,upper)
                else:
                    a=sign[v]-sv;b=bv-offset[v]
                    if a==0 and b!=0:return False
                    if a:
                        if b%a:return False
                        lo=max(lo,b//a);hi=min(hi,b//a)
                if lo>hi:return False
    return True

def check():
    out={}
    for seed,c in [(358,8),(359,13)]:
        matrix=Camera(seed).expose(np.eye(N))
        edges=components(matrix)
        d={}
        for part,idx in [('val',val),('test',test)]:
            for name,fn in [('early',before),('late',after)]:
                images=fn(X[idx],matrix,c)
                bad=[i for i,row in enumerate(images) if not feasible(row,c,edges)]
                if name=='early':assert not bad
                d[part+'_'+name]=dict(count=len(bad),first=bad[0]+1 if bad else None)
        out[seed]=d
    return out
if __name__=='__main__':print(json.dumps(check(),indent=2))
