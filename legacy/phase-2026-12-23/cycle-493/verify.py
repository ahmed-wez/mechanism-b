"""Independent obedience LP and information-value LP; use linear inequalities for every message."""
from fractions import Fraction as F
from pathlib import Path
import json,sys
import numpy as np
from scipy.optimize import linprog
from compile import compile_menu
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'cycle-492'))
from study import mass

def check(src,a,b):
    k,atoms,stats=compile_menu(src,a,b)
    w=np.array([float(sum(r)/sum(map(sum,src))) for r in src])
    p=np.array([float(r[1]/sum(r)) for r in src])
    fee=float(a/(1-a)); bound=float(b)
    ans=[];largest=0.
    source=list(zip(w,p))
    points=sorted(set([0.,1.,bound]+list(p)+[float(q) for _,q in atoms]))
    for strike in points:
        signed=p-fee*(1-p)
        # Four messages: joint recommendation (early approval, later threshold choice).
        actions=[(i,j) for i in (0,1) for j in (0,1)]
        keep=np.tile(np.eye(len(w)),4)
        obey=[]
        for col,(i,j) in enumerate(actions):
            for z,cut in ((i,bound),(j,strike)):
                row=np.zeros(4*len(w));row[col*len(w):(col+1)*len(w)]=(1-2*z)*(p-cut)
                obey.append(row)
        private=np.concatenate([i*signed for i,j in actions])
        science=np.concatenate([j*(p-strike) for i,j in actions])
        opts=dict(A_ub=obey,b_ub=np.zeros(8),bounds=(0,None),method='highs')
        first=linprog(-private,A_eq=keep,b_eq=w,**opts)
        assert first.success
        expected=float(stats['compiled']['private'])
        assert abs(-first.fun-expected)<1e-8
        best=linprog(-science,A_eq=np.vstack([keep,private]),b_eq=np.append(w,expected),**opts)
        assert best.success
        actual=sum(float(v)*max(0.,float(q)-strike) for v,q in atoms)
        largest=max(largest,abs(-best.fun-actual))
        assert largest<1e-8
        raw=sum(v*max(0.,q-strike) for v,q in source)
        ans.append((raw-actual,strike))
    bestgap,t=max(ans)
    return dict(checks=len(points)*2,max_error=largest,max_lost_value=bestgap,selected_threshold=t)
r=json.loads((here/'results.json').read_text())
out=[check(mass,F(1,5),F(3,4))]
for case in r['transfer']:
    out.append(check([[F(v) for v in row] for row in case['rows']],F(1,5),F(3,4)))
(here/'verification.json').write_text(json.dumps(out,indent=2))
print(sum(s['checks'] for s in out),max(s['max_error'] for s in out),out[0])
for i,case in enumerate(r['transfer']):
    if case['stats']['feasible']: print(i,case['target'],case['sensors'],case['stats'],out[i+1])
for margin in [F(3,4),F(19,25)]:
    print(margin,compile_menu(mass,F(1,5),margin)[2])
