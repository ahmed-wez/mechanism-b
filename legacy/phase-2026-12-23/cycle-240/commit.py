"""Choose a teacher before deployment; audit robustness across evaluation classrooms."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog

def uncertainty(profiles,depth,targeted):
    patterns=np.unique(profiles,axis=0)
    K=np.zeros((15,15))
    def split(g,n):
        v=patterns[:,g].sum(1);score=np.minimum(v,len(g)-v)
        if targeted and 0 in g:
            score=np.where(patterns[:,0],len(g)-v,v)
        if not n or max(score)==0:
            K[np.ix_(g,g)]=1/len(g)
            return
        mask=patterns[score.argmax(),g];split(g[mask],n-1);split(g[~mask],n-1)
    split(np.arange(15),depth)
    return K

def losses(X,old,new,fit,pool,ev,depth,targeted=False):
    # Row j: observed result of construction j on each future case, averaged over
    # the child's posterior draw. Inputs are available before the teacher acts.
    pred=[];risk=[];hrisk=[];forecasts=[]
    for cols in ([0,1,2],[0,1],[0,2]):
        xx=X[:,cols]
        for t in (0,.25,.5,.75,1):
            targets=np.column_stack((old@np.array([1-t,t]),new@np.array([1-t,t])))
            coef=np.linalg.lstsq(xx[fit],targets[fit],rcond=None)[0]
            pred.append(np.round(xx[pool]@coef[:,0],10))
            child=xx[ev]@coef[:,1]
            forecasts.append(child);risk.append((child-new[ev,1])**2);hrisk.append((child-new[ev,0])**2)
    pred=np.array(pred).T;i,j=np.triu_indices(len(pred),1)
    K=uncertainty(pred[i]>pred[j],depth,targeted)
    return K@risk,K@hrisk,K,np.asarray(risk),np.asarray(hrisk),np.asarray(forecasts)

def robust(gains):
    # row policies, column worlds. Positive value => one lottery wins in every world.
    m,n=gains.shape
    primal=linprog(np.r_[np.zeros(m),-1.],A_ub=np.column_stack((-gains.T,np.ones(n))),b_ub=np.zeros(n),
                   A_eq=[np.r_[np.ones(m),0]],b_eq=[1],bounds=[(0,None)]*m+[(None,None)])
    dual=linprog(np.r_[np.zeros(n),1.],A_ub=np.column_stack((gains,-np.ones(m))),b_ub=np.zeros(m),
                 A_eq=[np.r_[np.ones(n),0]],b_eq=[1],bounds=[(0,None)]*n+[(None,None)])
    assert primal.success and dual.success
    lower=min(primal.x[:-1]@gains); upper=max(gains@dual.x[:-1])
    assert abs(lower-upper)<1e-8
    return dict(value=lower,policy=primal.x[:-1].tolist(),world_prior=dual.x[:-1].tolist(),
                pure_value=float(gains.min(axis=1).max()),informed_value=float(gains.max(axis=0).min()))

def run(path,targeted):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()=='430055b4633eaaf87879bb38eb4b1c9425b91e1d7f529029dc1883e33d91df0a'
    d=pd.read_csv(path).query('Honors==0')
    foldof={c:i%3 for _,g in d.groupby(['Year','GPTBase','GPTTutor']) for i,c in enumerate(sorted(g.Class.unique()))}
    w=d.pivot(index=['Year','Class','Student ID'],columns='Session',values=['Part2Tot','Part3Tot']).dropna()
    cl=w.index.get_level_values('Class').to_numpy();fold=np.array([foldof[c] for c in cl])
    y=[w.loc[:,[('Part3Tot',s),('Part2Tot',s)]].to_numpy() for s in range(1,5)]
    x=[np.column_stack((np.ones(len(w)),v)) for v in y]
    worlds=[];summary=[];past=[];direct=[];ensemble=[];gradients=[]
    private=np.array([4,9,14])
    for k in range(3):
        fit=fold==k;pool=fold==(k+1)%3;ev=fold==(k+2)%3
        # Simulate one prior teaching/refitting task on founder records only.
        # Held classroom supplies validation outcomes; other founder rows also
        # supply query INPUTS (all from session one).
        estimates=[]
        for c in sorted(set(cl[fit])):
            rest=fit&(cl!=c);v=cl==c
            L,_,_,_,_,_=losses(x[0],y[1],y[2],rest,rest,v,2,targeted)
            estimates.append(L.mean(1))
        past.append(np.array(estimates))
        pre=np.mean(estimates,axis=0)
        choices={'history_private':int(private[pre[private].argmin()]),'history_any':int(pre.argmin()),'fixed_full_private':4}
        L,B,K,raw,rawH,forecasts=losses(x[1],y[2],y[3],fit,pool,ev,2,targeted)
        classroom=np.array([L[:,cl[ev]==c].mean(axis=1) for c in sorted(set(cl[ev]))])
        hclass=np.array([B[:,cl[ev]==c].mean(axis=1) for c in sorted(set(cl[ev]))])
        gains=classroom[:,[0]]-classroom
        worlds.append(gains.T)
        mean_prediction=K[0]@forecasts
        # For these specific survivor sets the ensemble compiles to ONE ordinary fit.
        assert np.all(np.flatnonzero(K[0])<5)
        mix=K[0,:5]@np.array([0,.25,.5,.75,1])
        single_fit=np.linalg.lstsq(x[1][fit],y[3][fit]@np.array([1-mix,mix]),rcond=None)[0]
        assert np.allclose(mean_prediction,x[1][ev]@single_fit,atol=1e-12,rtol=0)
        variance=K[0]@((forecasts-mean_prediction)**2)
        assert np.allclose(L[0]-(mean_prediction-y[3][ev,1])**2,variance)
        ensemble.append(np.array([variance[cl[ev]==c].mean() for c in sorted(set(cl[ev]))]))
        # A positive slope gives a gain from an infinitesimal deterministic
        # mixture away from the H prediction toward a directly fitted predictor.
        gradients.append(np.array([(-2*(forecasts-forecasts[0])*(forecasts[0]-y[3][ev,1]))[:,cl[ev]==c].mean(1)
                                    for c in sorted(set(cl[ev]))]).T)
        direct.append(np.column_stack([classroom[i,0]-raw[:,cl[ev]==c].mean(1)
                                       for i,c in enumerate(sorted(set(cl[ev])))]))
        challenge=losses(x[1],y[2],y[3],fit,pool,ev,3,targeted)
        summary.append(dict(H_survivors=np.flatnonzero(K[0]).tolist(),same_H_mild_child_law=bool(np.array_equal(K[0],K[1])),
                            H_fidelity=float(K[0,0]),H_fidelity_three=float(challenge[2][0,0]),
                            same_H_mild_law_three=bool(np.array_equal(challenge[2][0],challenge[2][1])),
                            mild_parent_min_gain=float(gains[:,1].min()),mild_parent_max_gain=float(gains[:,1].max()),
                            choices=choices,classes=len(classroom),results={name:dict(mean_founder_gain=float(gains[:,idx].mean()),
                 classes_strict_win=int(sum(gains[:,idx]>1e-10)),classes_strict_loss=int(sum(gains[:,idx]<-1e-10)),
                 mean_exam_mse_change=float((hclass[:,idx]-hclass[:,0]).mean()),H_fidelity=K[idx,0]) for name,idx in choices.items()},
                 unrestricted_oracle_gain=float(gains[:,private].max(axis=1).mean())))
    G=np.concatenate(worlds,axis=1)
    histories=np.concatenate(past)
    priorG=(histories[:,[0]]-histories).T
    history=robust(priorG[private]); deployed=history['policy']@G[private]
    def shift(gain):
        m,n=gain.shape;u=np.full(n,1/n);I=np.eye(n)
        # Seek closest class weights where H ties or beats every listed rival.
        A=np.vstack([np.column_stack((gain,np.zeros_like(gain))),np.column_stack((I,-I)),np.column_stack((-I,-I))])
        sol=linprog(np.r_[np.zeros(n),np.full(n,.5)],A_ub=A,b_ub=np.r_[np.zeros(m),u,-u],
                    A_eq=[np.r_[np.ones(n),np.zeros(n)]],b_eq=[1],bounds=(0,None))
        if sol.status==2:return None
        assert sol.success and max(gain@sol.x[:n])<1e-8
        return dict(min_total_variation=sol.fun,max_gain_at_witness=float(max(gain@sol.x[:n])),class_weights=sol.x[:n].tolist())
    directG=np.concatenate(direct,axis=1)
    broad=np.vstack([G[1:],directG[1:]])
    derivative=np.concatenate(gradients,axis=1)
    convex_and_teachers=np.vstack([derivative[1:],G[1:]])
    ens=np.concatenate(ensemble)
    diagnosis=dict(ensemble_gain_range=[float(ens.min()),float(ens.max())],ensemble_gain_mean=float(ens.mean()),convex_and_teachers_restoring_prior_tv=(shift(convex_and_teachers) if targeted else None),private_teachers=shift(G[private]),all_other_teachers_plus_other_direct=shift(broad),
                   direct_private_means=directG[private].mean(1).tolist(),broad_maximin=robust(broad))
    return dict(shift_audit=diagnosis,rotations=summary,classes=G.shape[1],private_teachers=private.tolist(),
        hindsight_cert=robust(G[private]),prior_calibration_cert=history,prior_mixture_deployed_mean=float(deployed.mean()),
        prior_mixture_deployed_min=float(deployed.min()),
        class_gains=G[private].tolist(),pure_H_best_against_all_private_classes=int(np.sum(G[private].max(axis=0)<-1e-10)),
        rolling_precommit_mean=float(np.average([r['results']['history_private']['mean_founder_gain'] for r in summary],weights=[r['classes'] for r in summary])))
if __name__=='__main__':print(json.dumps({k:run(sys.argv[1],v) for k,v in [("balanced",False),("targeted",True)]},indent=2))
