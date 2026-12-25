"""Enumerate all 128 deterministic three-step adaptive trees and verify mixtures by LP."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
from scipy.optimize import linprog
from science import coverage
P=Path(__file__).resolve().parent
out={}
for name,s,b in [('FB',F(21,80),F(15,91)),('IG_first',F(2,3),F(1,3))]:
    archive=json.loads((P/'results.json').read_text())[name]
    xbest=1-(1-s)**3;hbest=1-(1-b)**3
    pairs=[]
    for tree in product('NB',repeat=7):
        xp=hp=F(0)
        for seq in product((0,1),repeat=3):
            node=0;mass=F(1);found=hist=False
            for bit in seq:
                arm=tree[node];p=s if arm=='N' else b
                mass*=p if bit else 1-p
                found|=bool(bit)
                hist|=bool(bit and arm=='B')
                node=2*node+1+bit
            xp+=mass*found;hp+=mass*hist
        pairs.append((xp,hp))
    rows=[[float(opt-v[j]) for v in pairs]+[-1] for j,opt in enumerate((xbest,hbest))]
    lp=linprog([0]*len(pairs)+[1],A_ub=rows,b_ub=[0,0],A_eq=[[1]*len(pairs)+[0]],b_eq=[1])
    assert lp.success and abs(lp.fun-float(F(archive['adaptive']['worst_regret'])))<1e-9
    extra=s*(1-(1-b)**2)+(1-s)*s*b
    assert max(h for x,h in pairs if x==xbest)==extra
    assert coverage('NNN',s,b,True)[:2]==(xbest,extra)
    # Plug-in principal strata, no monotonicity or common-individual linkage.
    overlap_lo=max(0,s+b-1);overlap_hi=min(s,b)
    out[name]={'recent_max':str(xbest),'broad_max':str(hbest),
               'history_without_recent_loss':str(extra),'LP_regret':lp.fun,
               'narrow_only_interval':[str(s-overlap_hi),str(s-overlap_lo)],
               'broad_only_interval':[str(b-overlap_hi),str(b-overlap_lo)]}
(P/'check.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
