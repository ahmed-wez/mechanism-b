"""One-bit handoff, unrestricted history processing. Exact best-response oracle."""
from itertools import combinations, product
from math import lcm
from time import perf_counter
from dominance import F, Path, UP, fixed, json, law, np, pack, solve, worlds

def best_response(m,h,y,w):
    scale=lcm(*(p.denominator for p in w))
    utility=np.array([int(p*scale) for p in w])@UP
    profiles=list(product(range(2),repeat=2))
    scores=[]
    for a,b in profiles:
        good=(b==y).astype(int)
        scores.append(m[:,a]*utility[2+good]+m[:,1-a]*utility[good])
    best=-1
    for i,j in combinations(range(4),2):
        use=np.where(scores[i]>=scores[j],i,j)
        idx=np.arange(len(y))
        values=np.array(scores)[use,idx]
        if np.all(use==3*h):
            alternate=np.where(use==i,j,i)
            loss=values-np.array(scores)[alternate,idx]
            k=loss.argmin()
            use[k]=alternate[k]
            values[k]-=loss[k]
        total=int(values.sum())
        if total>best:
            best=total
            winner=use.copy()
    dist=law(m,y,(winner//2,winner%2))
    assert int(dist@utility)==best and np.any(winner!=3*h)
    return dist,''.join(str(x) for x in winner)

def brute_worlds(n):
    counts=np.zeros((4**n,2),dtype=int)
    for path in product(product(range(2),repeat=3),repeat=n):
        idx=parity=0
        weight=1
        for d,u,v in path:
            idx=4*idx+2*u+v
            parity^=d
            weight*=(7 if u==d else 1)*(3 if v==d else 1)
        counts[idx,parity]+=weight
    return counts

def main():
    started=perf_counter()
    results={}
    for n in range(1,5):
        _,m,h,y=worlds(n)
        assert np.array_equal(m,brute_worlds(n))
        r,d,names=fixed(n)
        initial=len(d)
        while True:
            margin,w,_=solve(r,d)
            dist,code=best_response(m,h,y,w)
            gap=sum(x*int(v) for x,v in zip(w,(r-dist)@UP.T))/int(r.sum())
            if gap>=margin:break
            assert tuple(dist) not in set(map(tuple,d))
            d=np.vstack([d,dist])
            names.append(code)
        row=pack(r,d,names)
        row.pop('best_single') # pool-specific, not a full-space optimum
        row['separation_rounds']=len(d)-initial+1
        row['oracle_gap']=str(gap)
        if n<=2:
            # Independent enumeration of all binary handoff codes and all pairs of decodes.
            scale=lcm(*(p.denominator for p in w))
            u=np.array([int(p*scale) for p in w])@UP
            bits=np.arange(2**len(m),dtype=np.uint64)[:,None]>>np.arange(len(m),dtype=np.uint64)&1
            value=-1
            for i,j in combinations(range(4),2):
                codes=np.where(bits,j,i)
                ok=np.any(codes!=3*h,axis=1)
                right=(codes%2==y).astype(int)
                correct=m[np.arange(len(m)),codes//2]
                scores=(correct*u[2+right]+(m.sum(axis=1)-correct)*u[right]).sum(axis=1)
                value=max(value,int(scores[ok].max()))
            assert value==int(dist@u)
        results[n]=row
        print(n,margin,row['separation_rounds'],flush=True)
    results['wall_seconds_unrestricted_and_checks']=round(perf_counter()-started,3)
    Path('unrestricted.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
