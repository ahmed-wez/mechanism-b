"""Exhaustive symmetry-reduced check over all lawful inheritance records."""
from itertools import permutations,combinations_with_replacement
import json
from repair import designer,tables
out={}
for mode in ('permuted_floors','including_loss'):
    n=0;gaps=[];dist={}
    for b in combinations_with_replacement(range(1,6),3):
        fs=tuple(sorted(set(permutations(b))))
        if mode=='including_loss':fs=((0,0,0),)+fs
        # All permutations of future floors are available. Renaming service items
        # therefore leaves the worst-case acquisition complexity invariant.
        for hist in combinations_with_replacement([0,*range(max(b)+1,6)],3):
            n+=1
            h=designer(b,hist,fs,'H')[0];p=designer(b,hist,fs,'P')[0];hp=designer(b,hist,fs,'HP')[0]
            key=f'{h}/{p}/{hp}';dist[key]=dist.get(key,0)+1
            if hp>h:gaps.append(dict(floors=b,history=hist,H=h,P=p,HP=hp))
        designer.cache_clear();tables.cache_clear()
    out[mode]=dict(records=n,depth_histogram=dist,gap_count=len(gaps),examples=gaps[:3])
print(json.dumps(out,indent=2))
