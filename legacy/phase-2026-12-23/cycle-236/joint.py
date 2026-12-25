"""Sharp derivative bounds for marginal withdrawal rates, recomputing later science."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
FEATURES=[[0],[0,6],[0,5,6],list(range(7))]

def bounds(bits,delta,rates):
    A=bits[1:].T
    ends=[]
    for sign in (1,-1):
        sol=linprog(sign*delta[1:],A_eq=A,b_eq=rates,bounds=(0,None),method='highs')
        assert sol.success
        q=sol.x;dual=sol.eqlin.marginals
        assert np.max(abs(A@q-rates))<1e-7
        assert np.max(dual@A-sign*delta[1:])<1e-7
        assert abs(dual@rates-sol.fun)<1e-8
        ends.append(dict(slope=float(sign*sol.fun),event_rates={str(i+1):v for i,v in enumerate(q) if v>1e-9},
                         dual_prices=(sign*dual).tolist()))
    return ends

def all_losses(z,y,cl,own,donors,test):
    classes=own+donors;n=len(donors)
    masks=np.arange(2**n)
    bits=(masks[:,None]>>np.arange(n))&1
    active=np.column_stack([np.ones((len(bits),len(own))),1-bits])
    best=np.full(len(bits),np.inf);errors=np.zeros((len(bits),2));selected=np.zeros(len(bits),int)
    for j,cols in enumerate(FEATURES):
        zz=z[:,cols]
        gram=np.array([zz[cl==c].T@zz[cl==c] for c in classes])
        rhs=np.array([zz[cl==c].T@y[cl==c] for c in classes])
        Y2=np.array([np.sum(y[cl==c]**2) for c in classes])
        G=np.einsum('sc,cij->sij',active,gram)
        B=np.einsum('sc,cij->sij',active,rhs)
        score=np.zeros(len(bits))
        for h in range(len(classes)):
            use=np.flatnonzero(active[:,h])
            co=np.linalg.solve(G[use]-gram[h],B[use]-rhs[h])
            score[use]+=Y2[h]-2*np.einsum('sij,ij->s',co,rhs[h])+np.einsum('sik,ij,sjk->s',co,gram[h],co)
        win=score<best
        co=np.linalg.solve(G[win],B[win])
        preds=np.einsum('ti,sij->stj',zz[test],co)
        errors[win]=np.mean((preds-y[test])**2,axis=1);selected[win]=j;best[win]=score[win]
    # Independent direct least-squares fits with class validation for selected masks.
    def direct(mask):
        ids=[c for c,flag in zip(classes,active[mask]) if flag]
        m=np.isin(cl,ids);answers=[]
        for cols in FEATURES:
            zz=z[:,cols];ss=0.
            for c in ids:
                t=m&(cl!=c);v=cl==c
                fit=np.linalg.lstsq(zz[t],y[t],rcond=None)[0]
                ss+=np.sum((zz[v]@fit-y[v])**2)
            full=np.linalg.lstsq(zz[m],y[m],rcond=None)[0]
            answers.append((ss,np.mean((zz[test]@full-y[test])**2,axis=0)))
        return min(answers,key=lambda x:x[0])[1]
    delta=errors[:,1]-errors[0,1];ends=bounds(bits,delta,np.ones(n))
    check={0,len(bits)-1,1,*[int(i) for e in ends for i in e['event_rates']]}
    for i in check:assert np.max(abs(direct(i)-errors[i]))<1e-10
    return dict(cohorts=n,masks=len(bits),direct_checks=len(check),
                method_counts=np.bincount(selected,minlength=4).tolist(),
                baseline=errors[0].tolist(),solo_slopes=delta[1<<np.arange(n)].tolist(),
                independent=sum(delta[1<<np.arange(n)]),synchronous=delta[-1],bounds=ends)

def run(path):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()=='430055b4633eaaf87879bb38eb4b1c9425b91e1d7f529029dc1883e33d91df0a'
    d=pd.read_csv(path).query('Honors==0')
    folds={c:i%3 for _,g in d.groupby(['Year','GPTBase','GPTTutor']) for i,c in enumerate(sorted(g.Class.unique()))}
    w=d.pivot(index=['Year','Class','Student ID'],columns='Session',values=['Part2Tot','Part3Tot']).dropna()
    cl=w.index.get_level_values('Class').to_numpy();fold=np.array([folds[c] for c in cl])
    z=np.column_stack([np.ones(len(w))]+[w[s,t] for t in (1,2,3) for s in ('Part2Tot','Part3Tot')])
    y=w.loc[:,[('Part3Tot',4),('Part2Tot',4)]].to_numpy()
    source=json.loads((ROOT.parent/'cycle-235/results.json').read_text())
    out=[]
    for k,row in enumerate(source):
        own=sorted(set(cl[fold==k]));potential=sorted(set(cl[fold==(k+1)%3]))
        donors=[c for c,v in zip(potential,row['baseline']['flags']) if v=='1']
        r=all_losses(z,y,cl,own,donors,fold==(k+2)%3)
        assert np.allclose(r['baseline'],row['baseline']['future_errors'])
        out.append(r)
    return out
if __name__=='__main__':
    with threadpool_limits(1):print(json.dumps(run(sys.argv[1]),indent=2))
