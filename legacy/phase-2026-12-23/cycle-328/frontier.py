"""Retrospective policy-class ceiling, distinct from the transferred policy."""
from fractions import Fraction as F
from pathlib import Path
import json,itertools
import numpy as np
from scipy.optimize import linprog
spec=json.loads(Path('procedure.json').read_text())
files=['g_dev','i_test','z_test']
cell=list(range(14))
matrix=[]
counts=[]
for f in files:
    a=np.load(f+'.npz')
    rows=[[[F(0),F(0)],0] for _ in cell]
    sizes=np.bincount(a['groups'])
    for X,y,g in zip(a['features'],a['labels'],a['groups']):
        H=int(X[tuple(spec['H'])]>0)
        P=int(X[tuple(spec['P'])]>0)
        if H==P:continue
        c=2*sum(int((X[k,j]>0)==bool(P)) for k,j in itertools.product(range(3),(0,2)))+P
        row=rows[c]
        row[1]+=1
        for j in (0,1):
            row[0][j]+=F(int(y[j])*(P-H),len(sizes)*int(sizes[g]))
    matrix.append([r[0] for r in rows]);counts.append([r[1] for r in rows])
D=np.array(matrix,float)
def solve(conditional):
    allowed=[not conditional or all(m[c][0]>=0 for m in matrix) for c in cell]
    bounds=[(0,int(q)) for q in allowed]+[(None,None)]
    constraints=[[*-r[:,0],0] for r in D]+[[*-r[:,1],1] for r in D]
    A=np.array(constraints)
    fit=linprog([0]*len(cell)+[-1],A_ub=A,b_ub=np.zeros(len(A)),bounds=bounds,method='highs')
    assert fit.success and np.max(A@fit.x)<1e-8
    return dict(worst_private_gain=fit.x[-1],overrides={i:x for i,x in enumerate(fit.x[:-1]) if x>1e-8},
                deltas=(D.transpose(0,2,1)@fit.x[:-1]).tolist())
cert=json.loads(Path('advice_rule.json').read_text())['certificates']
assert cert==[c for c in cell if matrix[0][c][0]>0 and matrix[0][c][1]>0]
for i,f in enumerate(files):
    expected=json.loads(Path('advice.json').read_text())[f]['difference']
    assert np.allclose([sum(matrix[i][c][j] for c in cert).__float__() for j in (0,1)],expected)
print(json.dumps(dict(conditional=solve(True),pooled=solve(False),counts=counts,
                      beneficiary_signs=[[int(x[0]>0)-int(x[0]<0) for x in m] for m in matrix]),indent=2))
# A positive combination of owner constraints gives a strict exact certificate.
active=[c for c in cell if any(n[c] for n in counts)]
for den in range(1,10001):
    weight=F(1,den)
    pooled=[matrix[0][c][0]+weight*matrix[2][c][0] for c in active]
    if max(pooled)<0:
        Path('certificate.json').write_text(json.dumps(dict(g_weight='1',z_weight=str(weight),
            active=active,coefficients=[str(x) for x in pooled],largest=float(max(pooled))),indent=2))
        break
else:
    raise ArithmeticError('No dual certificate in trial family')
