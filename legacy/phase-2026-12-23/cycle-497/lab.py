"""Anonymous twelve-station instrument. Only the ancestor can mark a named station."""
from itertools import combinations
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
N=12
def pack(indices):
    return sum(1<<int(i) for i in indices)
group=[tuple((s*i+j)%N for i in range(N)) for s in (1,-1) for j in range(N)]
safe=pack(range(0,N,2))
private=safe|2
def transform(mask,g):
    return pack(g[i] for i in range(N) if mask>>i&1)
def design():
    # Close each orbit once; only relabelings preserving both service payoffs are equivalent.
    done=set()
    rows=[]
    for w in range(1<<N):
        if w in done:
            continue
        images=[transform(w,g) for g in group]
        done.update(m for m,g in zip(images,group) if transform(safe,g)==safe and g[1]==1)
        distances=[(w^m).bit_count() for m in images]
        def separation(target):
            return min(d for d,g in zip(distances,group) if transform(target,g)!=target)
        # Equally likely clean material or a single toggled station.
        samples=np.array([[v]+[v^(1<<i) for i in range(N)] for v in images])
        readings,idx=np.unique(samples,return_inverse=True)
        idx=idx.reshape(len(group),N+1)
        h=np.array([[1 if g.index(i)%2==0 else -4 for i in range(N)] for g in group])
        f=np.array([[1 if g.index(i)%2==0 else (2 if g.index(i)==1 else -1)
                     for i in range(N)] for g in group])
        def post(scores):
            a=np.zeros((len(readings),N),int)
            for i,ii in enumerate(idx):
                np.add.at(a,ii,scores[i])
            return a
        fs,hs=post(f),post(h)
        # A protective tie is broken in the founder's favor.
        approve=(hs>0)|((hs==0)&(fs>0))
        rows.append(dict(w=w,k=w.bit_count(),dh=separation(safe),dp=separation(private),
                         full=min(distances[1:]),private_value=int(fs.clip(min=0).sum()),
                         founder_h=int(fs[approve].sum()),welfare_h=int(hs[approve].sum()),
                         ties=int((fs==0).sum())))
    return rows
def main():
    rows=design()
    target=6*24*13
    def best(role):
        return min((r for r in rows if r[role]>=3),key=lambda r:(r['k'],r['w']))
    frontier=[]
    for budget in range(N+1):
        feasible=[r for r in rows if r['k']<=budget]
        p=max(feasible,key=lambda r:r['private_value'])
        h=max(feasible,key=lambda r:r['founder_h'])
        exact=[r for r in feasible if r['dh']>=3]
        frontier.append(dict(budget=budget,p=p['private_value'],pw=p['w'],
                         h=h['founder_h'],hw=h['w'],exact=target if exact else None))
    out=dict(orbits=len(rows),denominator=24*13*12,best={key:best(key) for key in ('dh','dp','full')},
             frontier=frontier)
    (ROOT/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':
    main()
