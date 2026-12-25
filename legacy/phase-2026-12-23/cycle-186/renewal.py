"""Repeated reports, coherent caching and deterministic use of existing history variation."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import factorial
from pathlib import Path
import json
from frontier import entropy

def compositions(n,m):
    if m==1:
        yield (n,)
        return
    for i in range(n+1):
        for tail in compositions(n-i,m-1):yield (i,*tail)

def main():
    data=json.loads(Path('frontier.json').read_text())
    p=list(map(F,data['mass']));q=list(map(F,data['accuracy']))
    columns=[]
    for (e,o),f in zip(product([0,2],[1,3]),map(F,data['flow'])):
        if f:
            col=[F(0)]*4;col[e]=col[o]=f;columns.append(col)
    for e in [0,2]:
        rem=p[e]-sum(col[e] for col in columns)
        if rem:
            col=[F(0)]*4;col[e]=rem;columns.append(col)
    # A signal reveals its own calibrated probability only. Check distinguishability.
    assert len({sum(w*v for w,v in zip(col,q))/sum(col) for col in columns})==len(columns)
    rows=[[col[k]/p[k] for col in columns] for k in range(4)]
    repeat={}
    for n in [1,2,3,5,10]:
        total=F(0);best=F(0)
        for obs in compositions(n,len(columns)):
            mult=factorial(n)
            for count in obs:mult//=factorial(count)
            mass=[]
            for k in range(4):
                prob=p[k]*mult
                for pr,count in zip(rows[k],obs):prob*=pr**count
                mass.append(prob)
            total+=sum(mass);best+=max(sum(mass[::2]),sum(mass[1::2]))
        assert total==1
        repeat[n]=str(best)
    # Given the public beneficiary action, the 32 histories have 4,12,12,4
    # exchangeable atoms. Enumerate every count partition through dynamic programming.
    atoms=(4,12,12,4)
    unit=tuple(int(v*16384/c) for v,c in zip(p,atoms))
    assert sum(v*c for v,c in zip(unit,atoms))==16384
    valid=[]
    for group in product(*(range(v+1) for v in atoms)):
        weights=tuple(v*c for v,c in zip(group,unit));size=sum(weights)
        if not size or sum(weights[::2])<sum(weights[1::2]):continue
        prob=sum(float(v)*float(z) for v,z in zip(weights,q))/size
        valid.append((group,size/16384*entropy(prob)))
    @lru_cache(None)
    def solve(left):
        if not any(left):return 0,()
        first=next(i for i,v in enumerate(left) if v)
        cost=2;groups=()
        for group,term in valid:
            if not group[first] or any(v>cap for v,cap in zip(group,left)):continue
            sub,tail=solve(tuple(cap-v for cap,v in zip(left,group)))
            if term+sub<cost:cost=term+sub;groups=(group,*tail)
        return cost,groups
    loss,groups=solve(atoms)
    assert data['randomized']-1e-12<=loss<data['base']
    print('conditional rows',rows,'repeat',[(n,float(F(v))) for n,v in repeat.items()])
    print('history-aware',loss,groups,(data['base']-loss)/(data['base']-data['full']))
    out=dict(rows=[list(map(str,row)) for row in rows],private_rare_accuracy=repeat,
             deterministic_history_loss=loss,groups=groups,conditional_atom_weights=unit)
    Path('renewal.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
