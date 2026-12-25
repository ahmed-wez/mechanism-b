"""Enumerate all state-update phenotypes that may matter for downstream scientific workloads."""
import sys,json
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'cycle-181'))
from selection import score
def features(horizons):
    N=max(horizons)
    return np.stack([score(n,r)[0].ravel()*64**(N-n) for n in horizons for r in [8,0]],axis=1),8*64**N

def frontier(v):
    uniq,ids=np.unique(v,axis=0,return_index=True)
    keep=[]
    for i,row in enumerate(uniq):
        if not np.any(np.all(uniq>=row,axis=1)&np.any(uniq>row,axis=1)):keep.append(i)
    return uniq[keep],ids[keep]
def main():
    v,den=features(range(1,5));rows,ids=frontier(v)
    print('profiles',len(np.unique(v,axis=0)),'pareto',len(ids))
    # A smaller bank may cover even profiles that are not componentwise dominated.
    winners=[]
    for i,row in enumerate(rows):
        gaps=(row-np.delete(rows,i,0))/den
        lp=linprog([0]*v.shape[1]+[-1],A_ub=np.c_[-gaps,np.ones(len(gaps))],b_ub=np.zeros(len(gaps)),
                   A_eq=[[1]*v.shape[1]+[0]],b_eq=[1],bounds=[(0,1)]*v.shape[1]+[(None,None)])
        assert lp.success
        if lp.x[-1]>1e-9:winners.append(int(ids[i]))
    print('strict',winners,'pareto',ids.tolist())
    outside=[]
    for n in range(5,8):
        x,d=features([n])
        for j in range(101):
            s=j*x[:,0]+(100-j)*x[:,1];gap=int(s.max()-s[ids].max())
            if gap:outside.append((str(F(gap,100*d)),n,j,int(s.argmax())))
    report=dict(profiles=len(np.unique(v,axis=0)),pareto=ids.tolist(),strict_numeric=winners,
                high_horizon=max(outside,key=lambda x:F(x[0])) if outside else None)
    Path('repertoire.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
