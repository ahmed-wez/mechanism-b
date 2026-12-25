"""Optimize all sound two-read choices and check the full monitor's lower bound independently."""
import json
from functools import cache
import numpy as np
import study as s

r=json.loads((s.here/'monitors.json').read_text())
out={}
for target,rows in r.items():
    i=int(target)
    plans,A=s.enumerate_plans(i)
    f=[j for j in range(13) if j!=i]
    patterns=np.arange(4096)
    z={j:(patterns>>k)&1 for k,j in enumerate(f)}
    def evaltree(tree):
        if isinstance(tree,int):return np.full(4096,tree,dtype=bool)
        k,l,h=tree
        return np.where(z[k],evaltree(h),evaltree(l))
    for key,row in rows.items():
        allow=evaltree(row['tree'])
        # Any approving leaf fixes exactly two sensor bits. Test whether its whole cube is safe.
        implications={(j,a,k,b):not np.any((~allow)&(z[j]==a)&(z[k]==b))
                      for j in f for k in f if j!=k for a in range(2) for b in range(2)}
        good=[]
        for n,(j,k,l,m,h) in enumerate(plans):
            if all(not ((rule>>b)&1) or implications[j,a,sensor,b]
                   for a,rule,sensor in ((0,l,k),(1,h,m)) for b in range(2)):
                good.append(n)
        tp,fp=s.totals(A,s.bits[:,i],s.train)
        vt,vf=s.totals(A,s.bits[:,i],s.valid)
        best=max(good,key=lambda n:(tp[n]-4*fp[n],vt[n]-4*vf[n]))
        et,ef=s.totals(A,s.bits[:,i],s.test)
        # Independent recursive feasibility at each bounded depth (restricting irrelevant
        # variables is WLOG as they can be fixed to zero in any exact tree).
        rel=row['relevant']
        @cache
        def feasible(partial,depth):
            keep=np.ones(4096,bool)
            for k,b in partial:keep &= z[k]==b
            val=allow[keep]
            if np.all(val==val[0]):return True
            if not depth:return False
            return any(all(feasible(tuple(sorted((*partial,(k,b)))),depth-1) for b in (0,1))
                       for k in rel if all(k!=q for q,_ in partial))
        assert feasible((),row['depth'])
        assert not feasible((),row['depth']-1)
        out[f'{i}_{key}']=dict(sound_plan_count=len(good),nonnull=sum(bool(tp[n]+fp[n]) for n in good),
                                test=[int(et[best]),int(ef[best])],plan=plans[best].tolist())
print(out)
(s.here/'budget.json').write_text(json.dumps(out,indent=2))
