"""Independently check exact entry/selection intervals in a two-policy subproblem."""
import json,sys
from pathlib import Path
from itertools import product
import numpy as np
import entry
p=Path(sys.argv[1]);ds=[entry.locus.load(p,f[0])[0] for f in entry.locus.FILES]
old=json.loads((entry.HERE.parent/'cycle-279/results.json').read_text())['runs']
checks=0
for i,(a,b) in enumerate([ds,ds[::-1]],1):
    for side in ['Plaintiff','Defendant']:
        pay=entry.values(a,b,old[f'{i}/{side}'],side,True,True)
        for alt in [3,6]:
            # One record per empirical threshold quartile by row index, and each
            # feasible deterministic joint cost profile. One rival makes the
            # objective linear, so random costs cannot improve either extreme.
            subset=pay[np.linspace(0,len(pay)-1,4,dtype=int)][:,[0,alt],:]
            menus=[]
            for profile in subset:
                gains=np.round(profile[:,1],12)
                edges=sorted({0,*[x for x in gains if x>=0]})
                costs=edges+[(v+w)/2 for v,w in zip(edges,edges[1:])]+[edges[-1]+1]
                gaps=[]
                for cost in costs:
                    join=gains>=cost
                    if join[1] and not join[0]:continue
                    result=join*profile[:,0];gaps.append(result[0]-result[1])
                menus.append(gaps)
            vals=[sum(t)/4 for t in product(*menus)]
            solution=entry.audit(subset,True)
            assert np.allclose([min(vals),max(vals)],[solution['heterogeneous_min'],solution['heterogeneous_max']],rtol=0,atol=1e-9)
            checks+=1
print(f'{checks} independently enumerated entry subproblems passed')
