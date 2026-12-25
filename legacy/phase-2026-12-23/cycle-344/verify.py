"""Independent order-statistic and one-sided derivative certificates on raw cases."""
import sys,json
import numpy as np
from scipy.optimize import linprog
from utility import data,unrounded
out=json.load(open('transfer.json'))
a,f=data(sys.argv[1])
for row in out['raw']:
    k=row['rotation']; y=a[f==k]; v=unrounded(y,np.median(y[:,:2,0],axis=0),row['shared'])
    pr=v[:,:,1]; h=row['h']; ref=pr[h]
    w=np.array(row['dominance_weights'])
    prefixes=np.cumsum(np.sort(w@pr)-np.sort(ref))
    assert min(prefixes)>-2e-7 and abs(prefixes[-1]/len(ref)-row['dominance_gain'])<1e-9
    growth=np.array(row['growth_weights'])
    assert max(((1+pr)/(1+growth@pr)).mean(1))-1<2e-6
    if k and not row['shared']:
        cert=out['joint'];levels=np.array(cert['levels'])
        left=np.r_[cert['left'],cert['slopes']]
        right=np.r_[cert['slopes'],cert['right']]
        idx=np.searchsorted(levels,ref);assert np.allclose(levels[idx],ref)
        d=(pr-ref).T;n=len(ref)
        # At each kink the actual one-sided derivative is the smaller of the
        # two linear extrapolations. Optimize it over all portfolio directions.
        mat=np.vstack([np.c_[-d*s[idx,None],np.eye(n)] for s in (left,right)])
        opt=linprog(np.r_[np.zeros(32),-np.ones(n)/n],A_ub=mat,b_ub=np.zeros(2*n),
                    A_eq=[np.r_[np.ones(32),np.zeros(n)]],b_eq=[1],
                    bounds=[(0,None)]*32+[(None,None)]*n,method='highs')
        assert opt.success and -opt.fun<1e-8
print('All six lower-tail and log-growth tests passed. Common utility certified against all 32-plan portfolios in both supporting rotations.')
