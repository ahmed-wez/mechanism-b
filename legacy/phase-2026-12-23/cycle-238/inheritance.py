"""Behavioral inheritance of learning rules, using matched reference and transfer tasks."""
import hashlib,json,sys
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

def transmission(observations,depth):
    # Each query is an observed pair of feature vectors. Compress only identical
    # likelihood partitions; keep multiplicity for the uniform random-pair baseline.
    patterns,counts=np.unique(observations,axis=0,return_counts=True)
    n=observations.shape[1]
    def recurse(group,left):
        if left==0 or len(group)==1:return [group]
        num=patterns[:,group].sum(1);score=np.minimum(num,len(group)-num)
        best=score.argmax()
        if not score[best]:return [group]
        hit=patterns[best,group]
        return recurse(group[~hit],left-1)+recurse(group[hit],left-1)
    leaves=recurse(np.arange(n),depth)
    K=np.zeros((n,n))
    for group in leaves:K[np.ix_(group,group)]=1/len(group)
    passive=np.zeros_like(K)
    for row,c in zip(patterns,counts):
        for bit in (False,True):
            idx=np.flatnonzero(row==bit)
            if len(idx):passive[np.ix_(idx,idx)]+=c/len(idx)
    passive/=len(observations)
    for m in (K,passive):
        assert np.allclose(m,m.T) and np.allclose(m.sum(1),1) and np.linalg.eigvalsh(m)[0]>-1e-10
    return K,passive,leaves

def run(path):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()=='430055b4633eaaf87879bb38eb4b1c9425b91e1d7f529029dc1883e33d91df0a'
    d=pd.read_csv(path).query('Honors==0')
    foldof={c:i%3 for _,g in d.groupby(['Year','GPTBase','GPTTutor']) for i,c in enumerate(sorted(g.Class.unique()))}
    w=d.pivot(index=['Year','Class','Student ID'],columns='Session',values=['Part2Tot','Part3Tot']).dropna()
    fold=np.array([foldof[c] for c in w.index.get_level_values('Class')])
    x=np.column_stack([np.ones(len(w))]+[w[s,t] for t in (1,2) for s in ('Part2Tot','Part3Tot')])
    models=[(label,cols,t) for label,cols in [('full',list(range(5))),('recent',[0,3,4]),('exam_history',[0,2,4])]
            for t in (0,.25,.5,.75,1)]
    out=[]
    for k in range(3):
        train=fold==k;query=fold==(k+1)%3;test=fold==(k+2)%3
        pairs=np.array(list(combinations(range(query.sum()),2)))
        obs=[];pay=[];human=[]
        for label,cols,t in models:
            def learn(session):
                y=(1-t)*w['Part3Tot',session]+t*w['Part2Tot',session]
                return np.linalg.lstsq(x[train][:,cols],y.to_numpy()[train],rcond=None)[0]
            old=x[query][:,cols]@learn(3)
            # Compare forecasts rounded to ten decimals; return false on a tie.
            old=np.round(old,10)
            obs.append(old[pairs[:,0]]>old[pairs[:,1]])
            child=x[test][:,cols]@learn(4)
            pay.append(-np.mean((child-w['Part2Tot',4].to_numpy()[test])**2))
            human.append(-np.mean((child-w['Part3Tot',4].to_numpy()[test])**2))
        observations=np.array(obs).T;pay=np.array(pay);human=np.array(human)
        gap=pay[4]-pay[0]
        binary,random,_=transmission(observations[:,[0,4]],1)
        distinguish=np.mean(observations[:,0]!=observations[:,4])
        assert np.allclose(random@pay[[0,4]],pay[[0,4]].mean()+distinguish*(pay[[0,4]]-pay[[0,4]].mean()))
        suites={}
        for name,idx in [('ordered',np.arange(5)),('expanded',np.arange(15))]:
            runs={}
            for depth in (1,2,3,4,5):
                mat,rand,leaves=transmission(observations[:,idx],depth)
                for mode,M in [('active',mat)]+([('random',rand)] if depth==1 else []):
                    value=M@pay[idx];h=M@human[idx]
                    # Prior-covariance identity checked directly against posterior variance.
                    centered=pay[idx]-pay[idx].mean()
                    assert centered@(M@centered)>=-1e-12
                    runs[f'{mode}_{depth}']=dict(H_parent_founder=float(value[0]),P_parent_founder=float(value[4]),
                        best_gain_over_H=float(value.max()-value[0]),
                        winner_indices=idx[np.isclose(value,value.max(),rtol=0,atol=1e-12)].tolist(),
                        H_fidelity=float(M[0,0]),H_parent_exam_mse=float(-h[0]),P_parent_exam_mse=float(-h[4]),
                        distinguishable_leaves=len(leaves) if mode=='active' else None)
            suites[name]=runs
        out.append(dict(pair_count=len(pairs),clean_founder_gap=gap,random_pair_distinguishing_fraction=distinguish,
            binary_no_query_gap=0.,binary_random_pair_gap=float(np.diff(random@pay[[0,4]])[0]),
            binary_active_pair_gap=float(np.diff(binary@pay[[0,4]])[0]),clean_founder_payoffs=pay.tolist(),
            clean_beneficiary_payoffs=human.tolist(),suite=suites))
    # Independent three-rule witness, with a uniform prior. H identified;
    # private P and Q give one indistinguishable response.
    obs=np.array([[True,False,False]])
    mat,_,_=transmission(obs,1)
    assert np.allclose(mat@np.array([2.,3.,0.]),[2.,1.5,1.5])
    return out
if __name__=='__main__':print(json.dumps(run(sys.argv[1]),indent=2))
