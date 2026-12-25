"""Same-size opportunity-cost comparators for the T2-235 successor."""
from itertools import combinations
import hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
FEATURES=([0],[0,6],[0,5,6],list(range(7)))
def run(path):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()=='430055b4633eaaf87879bb38eb4b1c9425b91e1d7f529029dc1883e33d91df0a'
    d=pd.read_csv(path).query('Honors==0')
    folds={c:i%3 for _,g in d.groupby(['Year','GPTBase','GPTTutor']) for i,c in enumerate(sorted(g.Class.unique()))}
    w=d.pivot(index=['Year','Class','Student ID'],columns='Session',values=['Part2Tot','Part3Tot']).dropna()
    cl=w.index.get_level_values('Class').to_numpy()
    fold=np.array([folds[c] for c in cl])
    X=np.column_stack([np.ones(len(w))]+[w[s,t] for t in (1,2,3) for s in ('Part2Tot','Part3Tot')])
    Y=w.loc[:,[('Part3Tot',4),('Part2Tot',4)]].to_numpy()
    records=json.loads((ROOT.parent/'cycle-235/results.json').read_text())
    out=[]
    for k,record in enumerate(records):
        own=sorted(set(cl[fold==k]));pool=sorted(set(cl[fold==(k+1)%3]));held=fold==(k+2)%3
        ref=tuple(i for i,v in enumerate(record['baseline']['flags']) if v=='1')
        sizes=[int(sum(cl==c)) for c in pool]
        n=sum(sizes[i] for i in ref)
        options=[s for s in combinations(range(len(pool)),len(ref)) if sum(sizes[i] for i in s)==n]
        ids=own+pool
        pre=[]
        for cols in FEATURES:
            z=X[:,cols]
            pre.append((z,np.array([z[cl==c].T@z[cl==c] for c in ids]),
                        np.array([z[cl==c].T@Y[cl==c] for c in ids]),np.array([np.sum(Y[cl==c]**2) for c in ids])))
        def fit(s,direct=False):
            use=list(range(len(own)))+[len(own)+i for i in s]
            scores=[]
            for z,G,B,YY in pre:
                if direct:
                    mask=np.isin(cl,[ids[i] for i in use]);ss=0.
                    for i in use:
                        h=cl==ids[i];t=mask&~h
                        v=np.linalg.lstsq(z[t],Y[t],rcond=None)[0]
                        ss+=np.sum((z[h]@v-Y[h])**2)
                    model=np.linalg.lstsq(z[mask],Y[mask],rcond=None)[0]
                else:
                    g=G[use].sum(0);b=B[use].sum(0)
                    v=np.linalg.solve(g-G[use],b-B[use])
                    ss=YY[use].sum()-2*np.sum(v*B[use])+np.einsum('sik,sij,sjk->',v,G[use],v)
                    model=np.linalg.solve(g,b)
                scores.append((ss,np.mean((z[held]@model-Y[held])**2,axis=0)))
            return min(scores,key=lambda q:q[0])[1]
        ref_loss=fit(ref);base_loss=fit(())
        assert np.allclose(ref_loss,record['baseline']['future_errors'])
        assert np.allclose(base_loss,record['without_donors']['future_errors'])
        gains=np.array([fit(s)-ref_loss for s in options])
        checks={int(j) for j in np.r_[gains.argmin(0),gains.argmax(0)]}
        for j in checks:assert np.max(abs(fit(options[j],True)-ref_loss-gains[j]))<1e-10
        # Prospectively rank using only session 1-2 feature cross-products.
        # The constructor does not see session 3/4 labels or evaluation features.
        # Precision proxy: maximize determinant, or minimize variance on the
        # founder training population. These criteria are fixed for all rotations.
        base=pre[-1][1][:,:5,:5]
        prior=base[:len(own)].sum(0)
        scores=[]
        for s in options:
            info=prior+base[[len(own)+i for i in s]].sum(0)
            scores.append([np.linalg.slogdet(info)[1],-np.trace(np.linalg.solve(info,prior))])
        chosen=np.argmax(scores,axis=0)
        prospective={name:dict(swaps=len(set(options[idx])-set(ref)),
                               gain_of_reference=gains[idx].tolist())
                     for name,idx in zip(('determinant','founder_variance'),chosen)}
        out.append(dict(prospective=prospective,classes=len(ref),student_records=n,eligible_portfolios=len(options),
                        reference_loss=ref_loss.tolist(),deletion_gain=(base_loss-ref_loss).tolist(),
                        matched_gain_min=gains.min(0).tolist(),matched_gain_max=gains.max(0).tolist(),
                        alternative_beats_ref_count=(gains < -1e-10).sum(0).tolist(),
                        alternative_beats_both=int(np.all(gains < -1e-10,axis=1).sum()),
                        ref_beats_both=int(np.all(gains > 1e-10,axis=1).sum()),
                        min_class_swaps_private_reversal=min((len(set(s)-set(ref)) for s,g in zip(options,gains) if g[1]<-1e-10),default=None),
                        checked_extrema=len(checks)))
    return out
if __name__=='__main__':
    with threadpool_limits(1):print(json.dumps(run(sys.argv[1]),indent=2))
