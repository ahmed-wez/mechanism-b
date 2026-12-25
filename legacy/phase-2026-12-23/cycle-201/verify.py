"""Independent transcript check and a search over partial commitments on the final menu."""
from itertools import combinations,product
from functools import lru_cache
from pathlib import Path
from collections import Counter
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-199'))
from rights import admissible,options,dot
def gaps(key):
    n,p,old=key;t=admissible(n)
    acts=[a for a in options(n) if dot(p,a)<=dot(p,old) and a!=old]
    subsets=[(0,1),(0,2),(1,2)];res=[]
    for mask in range(8):
        menus=[(0,1,2)]+[m for k,m in enumerate(subsets) if mask>>k&1]
        signatures=[]
        for u in t:
            must_yes=must_no=0
            for k,a in enumerate(acts):
                returns=[dot(u,a)-dot(u,old)+max(u[j] for j in m)-max(u) for m in menus]
                if min(returns)>0:must_yes|=1<<k
                if max(returns)<0:must_no|=1<<k
            signatures.append((must_yes,must_no))
        worst=0
        for i,j in combinations(range(len(t)),2):
            a,b=signatures[i];c,d=signatures[j]
            if a&d or b&c:continue
            for l,r in subsets:
                dl=t[i][l]-t[i][r];dr=t[j][l]-t[j][r]
                if dl*dr<0:worst=max(worst,min(abs(dl),abs(dr)))
        res.append(worst)
    return res
def main():
    rows=json.loads(Path('results.json').read_text())['records'];cache={};counts=Counter()
    for row in rows:
        key=tuple(map(tuple,row['public_state']))
        if key not in cache:cache[key]=gaps(key)
        g=cache[key];assert [g[0],g[-1]]==[r['unlimited'] for r in row['robust'][:2]]
        assert all(g[i]<=g[j] for i,j in product(range(8),repeat=2) if i&j==i)
        k=max(i.bit_count() for i,v in enumerate(g) if v==g[0]);counts[k]+=1
    out=dict(max_options_preserving_open_regret=counts,
        strict_full_right_cost=sum(cache[tuple(map(tuple,r['public_state']))][-1]>cache[tuple(map(tuple,r['public_state']))][0] for r in rows),
        by_state=[(key,v) for key,v in cache.items()])
    print(counts,out['strict_full_right_cost']);Path('verified.json').write_text(json.dumps(out)+'\n')
if __name__=='__main__':main()
