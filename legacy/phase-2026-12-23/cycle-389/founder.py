"""Exact scientific payoff for installed, bypassable, and optionally retrofitted instruments."""
from directions import *
N=len(states);Q=len(targets);root=tuple(range(N))
probes=tuple(v for u in directions for v in (u,negative(u)))
@cache
def score(gs):
    return sum(max(sum(truth[i][j]==v for i in gs) for v in (-1,0,1)) for j in range(Q))
@cache
def splits(gs):
    return tuple(dict.fromkeys((tuple(i for i in gs if dot(states[i],a)<=0),
                                tuple(i for i in gs if dot(states[i],a)>0)) for a in probes))
@cache
def optimize(gs,d,mode,criterion='cash'):
    # Track least and greatest loss amongst policies tied on payoff and operation count.
    best=(score(gs),0,0,0)
    def key(v):
        return (-v[2],v[0],-v[1]) if criterion=='safe' else (v[0],-v[1])
    def merge(best,c):
        if key(c)>key(best):return c
        if key(c)==key(best):return (*best[:2],min(best[2],c[2]),max(best[3],c[3]))
        return best
    if not d or len(gs)==1:return best
    if mode=='optional':
        s=optimize(gs,d-1,'bypass',criterion)
        best=merge(best,(s[0],s[1]+len(gs),s[2],s[3]))
    for low,high in splits(gs):
        if not low or not high:continue
        l=optimize(low,d-1,mode,criterion)
        for assay in (('guard','bare') if mode=='bypass' else (('bare',) if mode=='optional' else (mode,))):
            r=optimize(high,d-1,mode,criterion) if assay=='guard' else (score(high),0,len(high),len(high))
            cand=(l[0]+r[0],len(gs)+l[1]+r[1],l[2]+r[2],l[3]+r[3])
            best=merge(best,cand)
    return best
if __name__=='__main__':
    result={}
    for d in (1,2,3,4,5,6,7):
        result[d]={}
        for mode in ('bare','guard','bypass','optional'):
            a,n,l,h=optimize(root,d,mode)
            result[d][mode]=dict(accuracy=str(F(a,N*Q)),reads=str(F(n,N)),lost=[l,h])
        a,n,l,h=optimize(root,d,'optional','safe')
        result[d]['safe_optional']=dict(accuracy=str(F(a,N*Q)),reads=str(F(n,N)),lost=[l,h])
    print(json.dumps(result,indent=1))
