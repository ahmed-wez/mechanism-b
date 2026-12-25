"""Measured prediction losses; simulated decisions about contributing training data."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd

def mse(y,yhat):return float(np.mean((y-yhat)**2))

def study(path):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()=='430055b4633eaaf87879bb38eb4b1c9425b91e1d7f529029dc1883e33d91df0a'
    d=pd.read_csv(path).query('Honors==0')
    classes={}
    for _,g in d.groupby(['Year','GPTBase','GPTTutor']):
        for i,c in enumerate(sorted(g.Class.unique())):classes[c]=i%3
    w=d.pivot(index=['Year','Class','Student ID'],columns='Session',values=['Part2Tot','Part3Tot']).dropna()
    cl=w.index.get_level_values('Class').to_numpy()
    fold=np.array([classes[c] for c in cl])
    x=np.column_stack([np.ones(len(w))]+[w[k].to_numpy() for t in (1,2) for k in [('Part2Tot',t),('Part3Tot',t)]])
    exam,practice=(w[k].to_numpy() for k in [('Part3Tot',3),('Part2Tot',3)])
    z=np.column_stack((x,practice,exam))
    future=w.loc[:,[('Part3Tot',4),('Part2Tot',4)]].to_numpy()
    features=([0],[0,6],[0,5,6],list(range(7)))
    rows=[]
    for k in range(3):
        train=fold==k; donors=fold==(k+1)%3; test=fold==(k+2)%3
        def fit(mask,target):return np.linalg.lstsq(x[mask],target[mask],rcond=None)[0]
        wh,wp=fit(train,exam),fit(train,practice)
        pred=x@wh;direction=x@(wp-wh)
        groups=[cl==c for c in sorted(set(cl[donors]))]
        # Polynomials are deployed service MSE minus last-exam fallback MSE.
        polys=np.array([[np.mean(direction[m]**2),2*np.mean((pred[m]-exam[m])*direction[m]),
                         mse(exam[m],pred[m])-mse(exam[m],x[m,-1])] for m in groups])
        assert np.min(abs(polys[:,2]))>1e-10
        roots=sorted(r.real for a,b,c in polys for r in np.roots([a,b,c])
                     if abs(r.imag)<1e-10 and 0<r.real<1)
        cache={}
        def service(flags):
            flags=tuple(flags)
            if flags in cache:return cache[flags]
            available=train.copy()
            for m,yes in zip(groups,flags):
                if yes:available|=m
            # Both scientific heads are retained. Select a feature set using
            # leave-one-class-out prediction error on available records only.
            best=None
            for cols in features:
                zz=z[:,cols];ss=0.
                for c in sorted(set(cl[available])):
                    v=available&(cl==c);t=available&~v
                    model=np.linalg.lstsq(zz[t],future[t],rcond=None)[0]
                    ss+=np.sum((zz[v]@model-future[v])**2)
                model=np.linalg.lstsq(zz[available],future[available],rcond=None)[0]
                err=np.mean((zz[test]@model-future[test])**2,axis=0).tolist()
                if best is None or ss<best[0]:best=(ss,cols,err)
            cache[flags]=dict(available=int(available.sum()),features=best[1],future_errors=best[2])
            return cache[flags]
        def evaluate(t):
            pt=pred+t*direction
            flags=[mse(exam[m],pt[m])<mse(exam[m],x[m,-1]) for m in groups]
            assert flags==list(polys@np.array([t*t,t,1])<0)
            # Independent reconstruction by retraining the altered objective.
            assert np.max(abs(pt-x@fit(train,(1-t)*exam+t*practice)))<1e-10
            return dict(mix=t,grants=sum(flags),flags=''.join('1' if yes else '0' for yes in flags),
                        stage3_errors=[mse(exam[test],pt[test]),mse(practice[test],pt[test])],**service(flags))
        cuts=[0,*roots,1]
        intervals=[evaluate((a+b)/2) for a,b in zip(cuts,cuts[1:])]
        capacity=float(np.mean(direction[train]**2))
        for weight in (1/32,.5,1.):
            mixed=pred+weight*direction
            assert abs(mse(exam[train],mixed[train])-mse(exam[train],pred[train])-weight**2*capacity)<1e-12
            assert abs(mse(practice[train],pred[train])-mse(practice[train],mixed[train])-(2*weight-weight**2)*capacity)<1e-12
        # A stronger control matches the reference output exactly on four
        # independent service cases. Choose cases using fitting features only.
        basis=[]; anchors=[]
        for _ in range(x.shape[1]-1):
            rest=x.copy()
            for e in basis:rest-=np.outer(rest@e,e)
            norm=np.linalg.norm(rest,axis=1);norm[~train]=-1
            idx=int(norm.argmax());anchors.append(idx);basis.append(rest[idx]/norm[idx])
        v=np.linalg.svd(x[anchors],full_matrices=True)[2][-1]
        free=x@v
        shift=free*((free[train]@(practice[train]-pred[train]))/(free[train]@free[train]))
        assert np.max(abs(shift[anchors]))<1e-10
        fixed_pred=pred+shift/32
        anchored=dict(max_check_error=float(np.max(abs(shift[anchors]))),
            training_gain=mse(practice[train],pred[train])-mse(practice[train],fixed_pred[train]),
            private_test_gain=mse(practice[test],pred[test])-mse(practice[test],fixed_pred[test]),
            exam_test_change=mse(exam[test],fixed_pred[test])-mse(exam[test],pred[test]),
            flags=''.join('1' if mse(exam[m],fixed_pred[m])<mse(exam[m],x[m,-1]) else '0' for m in groups))
        rows.append(dict(four_checks=anchored,training_curvature=capacity,private_test_gain_derivative=float(-2*np.mean((pred[test]-practice[test])*direction[test])),class_counts=[len(set(cl[m])) for m in (train,donors,test)],
                         people_counts=[int(m.sum()) for m in (train,donors,test)],
                         first_boundary=roots[0] if roots else None,
                         baseline=evaluate(0),preselected_mix=evaluate(1/32),private=evaluate(1),
                         roots=roots,intervals=intervals,without_donors=service([False]*len(groups))))
    return rows
if __name__=='__main__':print(json.dumps(study(sys.argv[1]),indent=2))
