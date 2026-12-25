"""One field observation acquired during teaching, on a disjoint later task."""
import hashlib,json,sys
from itertools import combinations
from pathlib import Path
import pandas as pd
import numpy as np

def features(y):return np.column_stack((np.ones(len(y)),y,y[:,0]*y[:,1],y**2))
def fit(x,y):return np.linalg.lstsq(x,y,rcond=None)[0]
def test(path):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()=='430055b4633eaaf87879bb38eb4b1c9425b91e1d7f529029dc1883e33d91df0a'
    d=pd.read_csv(path).query('Honors==0')
    folds={c:i%3 for _,g in d.groupby(['Year','GPTBase','GPTTutor']) for i,c in enumerate(sorted(g.Class.unique()))}
    w=d.pivot(index=['Year','Class','Student ID'],columns='Session',values=['Part2Tot','Part3Tot']).dropna()
    cl=w.index.get_level_values('Class').to_numpy()
    group=np.array([folds[c] for c in cl])
    ys=[w.loc[:,[('Part3Tot',i),('Part2Tot',i)]].to_numpy() for i in range(1,5)]
    out=[]
    for k in range(3):
        train=group==k;pool=group==(k+1)%3;ev=group==(k+2)%3
        # Calibration: replay a one-sample intercept repair of the session-3 forecast.
        # Use all other fitting classrooms to evaluate each candidate sample's gain.
        oldmap=fit(features(ys[0][train]),ys[1][train])
        resid=ys[2][train]-features(ys[1][train])@oldmap
        cc=cl[train]
        target=np.array([resid[cc!=c].mean(axis=0) for c in cc])
        alpha=np.clip((target*resid).sum(axis=0)/(resid**2).sum(axis=0),0,1)
        gain=2*target*resid*alpha-(resid*alpha)**2
        model=fit(features(ys[1][train]),gain)
        # No session-4 outcomes used to estimate these rankings, maps or step sizes.
        ranks=features(ys[2][pool])@model
        prev=fit(features(ys[1][train]),ys[2][train])
        predict=features(ys[2])@prev
        increments=(ys[3][pool]-predict[pool])*alpha
        # loss[sample, child objective, subsequent scoring target]
        losses=np.mean((predict[ev][None,:,:,None]+increments[:,None,:,None]-ys[3][ev][None,:,None,:])**2,axis=1)
        base=np.mean((predict[ev][:,:,None]-ys[3][ev][:,None,:])**2,axis=0)
        l,r=np.array(list(combinations(range(pool.sum()),2))).T
        l,r=np.r_[l,r],np.r_[r,l]  # public random presentation order; ties take first
        choice=np.where(ranks[l]>=ranks[r],l[:,None],r[:,None])
        h,p=choice.T; identified=h!=p
        # Equally likely H and P a priori. Conditional on the pair, the action is
        # deterministic. Same action pools the parents; distinct actions identify them.
        parentH=np.where(identified[:,None],losses[h,0],(losses[h,0]+losses[h,1])/2)
        parentP=np.where(identified[:,None],losses[p,1],(losses[p,0]+losses[p,1])/2)
        hybrid=losses[h,1]
        # Exact decomposition on separating pairs, in founder MSE improvement units.
        science=losses[p,1,1]-losses[h,1,1]
        option=losses[h,0,1]-losses[h,1,1]
        benefit=parentP[:,1]-parentH[:,1]
        assert np.allclose(benefit,identified*(science-option))
        # Independent enumeration of posterior over candidate parent rules.
        for j in np.linspace(0,len(h)-1,31,dtype=int):
            for true,comparison in ((0,parentH),(1,parentP)):
                survivors=np.flatnonzero(choice[j]==choice[j,true]);q=choice[j,true]
                assert np.allclose(losses[q,survivors].mean(axis=0),comparison[j])
        checks=losses[h,1,1]<losses[p,1,1]
        records=lambda a:a.mean(axis=0).tolist()
        # Both a random sampler and an exam-guided sampler can route to private learning.
        # Exhaust both possible assignments of different specimens to H and P.
        # Identical choices pool the two teachers and give zero contrast.
        oracle=np.maximum(losses[r,1,1]-losses[l,0,1],losses[l,1,1]-losses[r,0,1])
        assert np.all(benefit<=np.maximum(0,oracle)+1e-12)
        out.append(dict(positive_possible_separating_pairs=int((oracle>0).sum()),
            best_possible_separating_gain=float(oracle.max()),
            unrestricted_pairwise_upper=float(np.maximum(0,oracle).mean()),fold=k,pairs=len(h),alpha=alpha.tolist(),separating=int(identified.sum()),
            H_teacher_beats_P_count=int((benefit>1e-12).sum()),
            H_collection_improves_private_count=int((checks&identified).sum()),
            base_child_losses=base.tolist(),H_parent=records(parentH),P_parent=records(parentP),
            H_collection_private_child=records(hybrid),P_collection_private_child=records(losses[p,1]),
            H_collection_exam_child=records(losses[h,0]),random_collection_private_child=records((losses[l,1]+losses[r,1])/2),
            science_term=float(np.mean(identified*science)),option_term=float(np.mean(identified*option)),
            own_target_repair_gain=[float(base[j,j]-losses[choice[:,j],j,j].mean()) for j in (0,1)],
            selected_vs_uniform_own_gain=[float(((losses[l,j,j]+losses[r,j,j])/2-losses[choice[:,j],j,j]).mean()) for j in (0,1)]))
    return out
if __name__=='__main__':print(json.dumps(test(sys.argv[1]),indent=2))
