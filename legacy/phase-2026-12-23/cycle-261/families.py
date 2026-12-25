"""Compare joint action laws of two constructed scientists on disjoint classrooms."""
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-240'))
from commit import losses

def histogram(first,second,joint):
    out=np.zeros(4)
    for i,j in itertools.product(range(3),repeat=2):
        out[2*first[i]+second[j]]+=joint[i,j]
    return out

def analyze(pred,truth,classes):
    shared=np.eye(3)/3
    iid=np.full((3,3),1/9)
    reverse=np.fliplr(shared)
    histograms=[]
    conditional=[]
    rates=[]
    for c in sorted(set(classes)):
        v=np.flatnonzero(classes==c)
        a,b=np.triu_indices(len(v),1)
        # Remove pairs with equal recorded scores on either measure to make
        # both rankings scorable. This restriction is only for evaluation.
        keep=np.all(truth[v[a]]!=truth[v[b]],axis=1)
        a,b=v[a[keep]],v[b[keep]]
        if not len(a):
            continue
        ranks=(np.round(pred[:,a],10)<np.round(pred[:,b],10)).T.astype(int)
        keys,counts=np.unique(ranks[:,:3],axis=0,return_counts=True)
        conditional.append({tuple(k):ranks[(ranks[:,:3]==k).all(axis=1)].mean(axis=0) for k in keys})
        histograms.append([(k,n/len(a)) for k,n in zip(keys,counts)])
        rates.append(np.mean(ranks[:,:,None]!=(truth[a]<truth[b])[:,None,:],axis=0))
    transitions={}
    pairs=list(itertools.permutations(range(len(rates)),2))
    for i,j in pairs:
        for a,pa in histograms[i]:
            for b,pb in histograms[j]:
                key=(tuple(a),tuple(b))
                transitions[key]=transitions.get(key,0)+pa*pb/len(pairs)
    # Project all fifteen rules onto the same three-rule panel signatures.
    # Independent selection of student pairs conditional on distinct classes
    # makes the two predictions independent given a fixed rule and signatures.
    menu={key:np.zeros((4,15)) for key in transitions}
    for i,j in pairs:
        for a,pa in histograms[i]:
            for b,pb in histograms[j]:
                u=conditional[i][tuple(a)]
                v=conditional[j][tuple(b)]
                menu[tuple(a),tuple(b)]+=pa*pb/len(pairs)*np.array([(1-u)*(1-v),(1-u)*v,u*(1-v),u*v])
    targets=[]
    pure=[]
    distances={}
    for (a,b),p in transitions.items():
        targets.extend(p*histogram(a,b,iid))
        pure.extend(np.array([p*histogram(a,b,np.diag(row)) for row in np.eye(3)]).T)
    targets=np.array(targets)
    pure=np.array(pure)
    for key,joint in [('shared',shared),('reverse',reverse),('iid',iid)]:
        distances[key]=sum(p*abs(histogram(a,b,joint)-histogram(a,b,iid)).sum()/2
                            for (a,b),p in transitions.items())
    # Maximize bounded utility separation, independently minimize joint-law TV.
    n=len(targets)
    deviation=targets[:,None]-pure
    primal=linprog(np.r_[np.zeros(3),np.full(n,.5)],A_ub=np.vstack([
        np.column_stack([deviation,-np.eye(n)]),np.column_stack([-deviation,-np.eye(n)])]),
        b_ub=np.zeros(2*n), A_eq=[np.r_[np.ones(3),np.zeros(n)]],b_eq=[1])
    dual=linprog(np.r_[np.zeros(n),-1],A_ub=np.column_stack([-deviation.T,np.ones(3)]),
                 b_ub=np.zeros(3),bounds=[(0,1)]*n+[(None,None)])
    assert primal.success and dual.success and abs(primal.fun+dual.fun)<1e-9
    wide=np.vstack(list(menu.values()))
    assert np.allclose(wide[:,:3],pure)
    delta=targets[:,None]-wide
    full=linprog(np.r_[np.zeros(n),-1],A_ub=np.column_stack([-delta.T,np.ones(15)]),
                 b_ub=np.zeros(15),bounds=[(0,1)]*n+[(None,None)])
    assert full.success and abs(min(full.x[:-1]@delta)+full.fun)<1e-9
    rates=np.array(rates)
    def risks(joint):
        k=len(joint)
        return np.mean([np.einsum('ab,at,bt->t',joint,rates[i,:k],rates[j,:k])
                        for i,j in pairs],axis=0).tolist()
    rows={key:risks(m) for key,m in [('shared',shared),('independent',iid),('reverse',reverse),
                                       ('fixed_exam',np.diag([1,0,0])),('fixed_private',np.diag([0,0,0,0,1]))]}
    return dict(classes=len(rates),ordered_class_pairs=len(pairs),joint_tv_from_independent=distances,
                min_tv_over_shared_lotteries=primal.fun,closest_weights=primal.x[:3].tolist(),
                all_fifteen_projected_separation=-full.fun,bounded_utility_witness=-dual.fun, double_errors=rows,
                one_child_error=rates[:,:3].mean(axis=(0,1)).tolist())

def run(path):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()=='430055b4633eaaf87879bb38eb4b1c9425b91e1d7f529029dc1883e33d91df0a'
    d=pd.read_csv(path).query('Honors==0')
    folds={c:i%3 for _,g in d.groupby(['Year','GPTBase','GPTTutor']) for i,c in enumerate(sorted(g.Class.unique()))}
    w=d.pivot(index=['Year','Class','Student ID'],columns='Session',values=['Part2Tot','Part3Tot']).dropna()
    cl=w.index.get_level_values('Class').to_numpy()
    fold=np.array([folds[c] for c in cl])
    y=[w.loc[:,[('Part3Tot',s),('Part2Tot',s)]].to_numpy() for s in range(1,5)]
    x=np.column_stack([np.ones(len(w)),y[1]])
    rows=[]
    for k in range(3):
        ev=fold==(k+2)%3
        _,_,kernel,_,_,f=losses(x,y[2],y[3],fold==k,fold==(k+1)%3,ev,2)
        assert np.allclose(kernel[0],np.r_[np.full(3,1/3),np.zeros(12)])
        rows.append(analyze(f,y[3][ev],cl[ev]))
    return rows
if __name__=='__main__':
    print(json.dumps(run(sys.argv[1]),indent=2))
