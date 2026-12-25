"""Held-out replay of a two-generation calibration-panel choice."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'cycle-340'))
from experiment import data, matrices


def regress(X, y):
    # Prior precision one on slopes; intercept unpenalized.
    penalty = np.eye(X.shape[1])
    penalty[0, 0] = 0
    return np.linalg.solve(X.T @ X + penalty, X.T @ y)


def option_table(a, t, panels):
    x, _, y = matrices(a,t)
    return x,y,np.array([regress(x[p],y[p]) for p in panels])


def decide(loss, subset):
    return int(np.argmin(loss[:,subset].mean(axis=1)))


def run(path):
    a,fold = data(path)
    df=pd.read_csv(path).query('Honors==0')
    complete=df.pivot(index=['Year','Class','Student ID'],columns='Session',
                      values=['Part3Tot','Part2Tot']).dropna()
    classes=np.array(complete.index.get_level_values('Class'))
    assert np.allclose(a[:,0,0],complete['Part3Tot'][1])
    results=[]
    for k in range(3):
        train=np.flatnonzero(fold==k)
        val=fold==(k+1)%3
        test=fold==(k+2)%3
        panels=np.array_split(train[np.argsort(a[train,0,1],kind='stable')],6)
        x,y,pilot=option_table(a,0,panels)
        xx,yy,oracle=option_table(a,1,panels)
        for goal in (0,1):
            predictions=pilot[:,:,goal] @ x.T
            loss=(predictions-y[:,goal])**2
            subsets=[val]+[val & (classes!=c) for c in np.unique(classes[val])]
            choices=[decide(loss,s) for s in subsets]
            original=choices[0]
            reachable=sorted(set(choices))
            # Rights-aware restricted menu: minimum worst regret relative to full choice.
            risks=np.array([loss[:,s].mean(axis=1) for s in subsets])
            regret=risks-risks.min(axis=1)[:,None]
            fixed=int(regret.max(axis=0).argmin())
            rows=[]
            for s,j in zip(subsets,choices):
                full=xx[test] @ oracle[j,:,goal]
                # Refit on the legally selected panel alone, without other archive labels.
                isolated=xx[test] @ regress(xx[panels[j]],yy[panels[j],goal])
                assert np.allclose(full,isolated)
                # Different worlds agree on everything queried by the original successor.
                # If a missing panel's labels were all zero versus all one, refits differ by one.
                if j!=original:
                    w=regress(xx[panels[j]],np.ones(len(panels[j])))
                    assert np.allclose(xx[test] @ w,1)
                rows.append(dict(panel=j,goal_mse=float(np.mean((full-yy[test,goal])**2)),
                    stale_difference=float(np.mean(abs(full-xx[test] @ oracle[original,:,goal]))),
                    private_mse=float(np.mean((full-yy[test,1])**2))))
            # Cross-check panel choice by class-summed sufficient statistics after subtraction.
            total=loss[:,val].sum(1)
            for j,c in zip(choices[1:],np.unique(classes[val])):
                assert int(np.argmin(total-loss[:,val & (classes==c)].sum(1)))==j
            results.append(dict(fold=k,goal=['exam','practice'][goal],classes=len(subsets)-1,
                selected=original,reachable=reachable,changed=sum(j!=original for j in choices[1:]),
                initial_labels=len(panels[original]),reserve_labels=sum(len(panels[h]) for h in reachable),
                minimax_fixed=fixed,fixed_regret=float(regret[:,fixed].max()),
                static_private_validation=float(np.mean((predictions[original,val]-y[val,1])**2)),
                outcomes=rows))
        # Founder jointly selects a panel and an exam-loss weight using private outcomes.
        def founder(mask):
            options=[]
            for j,coef in enumerate(pilot):
                pred=x[mask] @ coef
                delta=pred[:,0]-pred[:,1]
                alpha=float(np.clip(delta @ (y[mask,1]-pred[:,1]) /
                                    max(delta @ delta,1e-30),0,1))
                score=float(np.mean((pred[:,1]+alpha*delta-y[mask,1])**2))
                options.append((score,j,alpha))
            return min(options)
        mixture=[founder(s) for s in subsets]
        err,j,alpha=mixture[0]
        pred=xx[test] @ (oracle[j] @ np.array([alpha,1-alpha]))
        copied=xx[test] @ regress(xx[panels[j]],yy[panels[j]] @ np.array([alpha,1-alpha]))
        assert np.allclose(pred,copied)
        results[-1]['founder']=dict(validation=err,panel=j,exam_weight=alpha,
            test_losses=np.mean((pred[:,None]-yy[test])**2,axis=0).tolist(),
            panel_set=sorted({v[1] for v in mixture}),weight_range=[min(v[2] for v in mixture),max(v[2] for v in mixture)])
    return results

if __name__=='__main__':
    print(json.dumps(run(sys.argv[1]),indent=2))
