"""Independent state-vector simulation and marginal-law verification."""
from itertools import combinations
import numpy as np
from organism import law,density,eta
from pathlib import Path
import json
for n in (1,2,3):
    for sites in combinations(range(4),n):
        marg=[]
        for cls in (-1,1):
            signs,p=law(cls);t={}
            for row,v in zip(signs,p):
                key=tuple(row[list(sites)]);t[key]=t.get(key,0)+v
            marg.append(t)
        assert all(abs(marg[0][k]-marg[1][k])<1e-12 for k in marg[0])
for cls in (-1,1):
    signs,p=law(cls)
    for label in (-1,1):
        env=np.zeros((16,16),complex);public=env.copy();after=env.copy()
        # independent local observer basis. Columns of U form a complete readout.
        U=np.array([[1,1],[1j,-1j]])/np.sqrt(2)
        U4=np.kron(np.kron(U,U),np.kron(U,U))
        for row,w in zip(signs,p):
            psi=np.zeros((16,16),complex);psi[0,0]=2**-.5
            for i in range(16):
                v=label/np.sqrt(2)
                for j,r in enumerate(row):
                    v*=np.sqrt(eta)*np.exp(.41j)*r if i>>j&1 else np.sqrt(1-eta)
                psi[15-i,i]+=v
            public+=w*psi@psi.conj().T
            env+=w*psi.T@psi.conj()
            branches=psi@U4.conj()
            after+=w*branches@branches.conj().T
        assert np.allclose(env,density(4,.41,cls,label))
        assert np.allclose(public,after)
print('All proper-subset sign laws match. Joint state-vector and nonselective public-state checks passed.')
