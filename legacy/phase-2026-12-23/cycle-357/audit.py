"""Counterfactual policy choice with optional active and passive order identification."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-356'))
from order_test import *
from scipy.optimize import linprog

val=split[1060:1360]
def infeasible(frames,m,c):
    # A necessary and sufficient condition for EARLY under relaxed real input levels.
    # Cheap local inequality first; for the remaining cases check the entire image.
    # HiGHS receives 2*frame, so all matrix entries and RHS have exact integer data.
    out=[]
    for image in frames:
        result=linprog(np.zeros(N),A_eq=2*m.T,b_eq=2*image,bounds=(0,c),method='highs')
        if result.status not in (0,2): raise RuntimeError(result.message)
        out.append(result.status==2)
    return np.array(out)

def report(seed,c):
    sensor=Camera(seed,c)
    white=sensor.expose(np.full(N,16))
    family=make_family(reset(Camera(356))[0])
    bank=np.random.default_rng(980).integers(0,17,size=(64,N))
    m,_=repaired(sensor,int(white[0]),family,bank)
    fns=(before,after)
    models=[]
    for mode in [(0,),(1,),(0,1)]:
        arrays=[fns[i](X[train],m,c)/16 for i in mode]
        # Keep total sample weight fixed when both counterfactual views are used.
        model=LogisticRegression(C=10,max_iter=1000).fit(np.concatenate(arrays),np.tile(y[train],len(mode)),
                    sample_weight=np.full(len(train)*len(mode),1/len(mode)))
        models.append(model)
    result={}; details={}
    for part,idx in [('validation',val),('test',test)]:
        scores={}
        for truth,fn in enumerate(fns):
            images=fn(X[idx],m,c)
            witness=infeasible(images,m,c)
            if truth==0:assert not witness.any()
            positions=np.flatnonzero(witness)
            cumulative=witness.cumsum()>0
            if part=='test':
                details[str(truth)]=dict(witnesses=int(sum(witness)),first=int(positions[0]+1) if len(positions) else None)
            estimates=[model.predict_proba(images/16) for model in models]
            for i,j in product(range(3),repeat=2):
                for obs,state in [('none',np.zeros(len(idx),bool)),('active',np.full(len(idx),bool(truth))),('passive',cumulative)]:
                    pred=np.where(state[:,None],estimates[j],estimates[i])
                    correct=int(sum(pred.argmax(1)==y[idx]))
                    release=pred[:,[8,9]].sum(1)<1/9
                    bad=int(sum(release&np.isin(y[idx],[8,9])))
                    good=int(sum(release))-bad
                    scores.setdefault(f'{obs}-{i}-{j}',[]).append([correct,good-8*bad,good,bad])
        result[part]=scores
    selected={}
    for measure,name in [(0,'transcription'),(1,'beneficiary')]:
        for method in ('none','passive','active'):
            keys=[k for k in result['validation'] if k.startswith(method)]
            key=max(keys,key=lambda k:sum(row[measure] for row in result['validation'][k]))
            testmean=np.mean(result['test'][key],axis=0)
            oracle=max(np.mean(result['test'][k],axis=0)[measure] for k in keys)
            selected[name+'_'+method]=dict(plan=key,mean=testmean.tolist(),oracle=float(oracle))
    return dict(selected=selected,details=details,all_scores=result)
from itertools import product
if __name__=='__main__':
    print(json.dumps({s:report(s,c) for s,c in [(358,8),(359,13)]},indent=2))
