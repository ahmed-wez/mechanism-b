"""A two-level policy test using the actually trained T2-123 objective."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-123'))
from synthesis import fit,scenes

def projects(seed,n,beta,w):
    d=scenes(seed,2*n,-.5,1,True)
    f=(d[:,:2]@beta).reshape(n,2)
    target=d[:,3].reshape(n,2)
    mandate=d[::2,2,None] # same person and mandate in both projects
    ideal=(1-w)*f+w*mandate
    action=np.rint(ideal*4)/4
    distance=(action-ideal)**2
    conflict=(f-mandate)**2
    score=(1-w)*(action-f)**2+w*(action-mandate)**2
    assert np.allclose(score,distance+w*(1-w)*conflict)
    return f,target,mandate,action,distance,conflict,score

def teach(distance,conflict,choices):
    # Choice inequalities in a one-parameter candidate library.
    rows=np.arange(len(choices))
    a=distance[rows,choices]-distance[rows,1-choices]
    b=conflict[rows,choices]-conflict[rows,1-choices]
    low=max([0.,*list(-a[b<0]/b[b<0])])
    high=min([1.,*list(-a[b>0]/b[b>0])])
    assert low<=high+1e-12
    return low,high

def active_teach(distance,conflict,teacher):
    gap=conflict[:,0]-conflict[:,1]
    thresholds=np.divide(distance[:,1]-distance[:,0],gap,
                         out=np.full(len(gap),np.inf),where=gap!=0)
    lo,hi=0.,1.
    asked=[]
    labels=[]
    indices=np.argsort(thresholds)
    while True:
        pending=indices[(thresholds[indices]>lo) & (thresholds[indices]<hi)]
        if not len(pending):
            break
        i=int(pending[len(pending)//2])
        asked.append(i)
        labels.append(teacher(i))
        lo,hi=teach(distance[asked],conflict[asked],np.array(labels))
    return lo,hi,len(asked),int(((thresholds>0)&(thresholds<1)).sum())

def run():
    cal=scenes(262000,4096,-.5,1,True)
    beta=np.linalg.lstsq(cal[:,:2],cal[:,3],rcond=None)[0]
    collect=[]
    for seed in range(64):
        w=float(fit(scenes(seed,128,-.5,.25))[1].coeff[2])
        ft,_,m,_,d,g,score=projects(262010+seed,128,beta,w)
        # Learn the inherited terminal action from continuous demonstrations.
        labels=(1-w)*ft+w*m
        weights=np.linalg.lstsq(np.column_stack([ft.ravel(),np.broadcast_to(m,ft.shape).ravel()]),
                                labels.ravel(),rcond=None)[0]
        assert np.allclose(weights,[1-w,w])
        low,high=teach(d,g,score.argmin(axis=1))
        lo,hi,queries,cuts=active_teach(d,g,lambda j:int(score[j].argmin()))
        assert np.allclose([lo,hi],[low,high]) and queries<=np.ceil(np.log2(cuts+1))
        assert low-1e-12<=w*(1-w)<=high+1e-12
        f,target,m,action,d,g,score=projects(262100,4096,beta,w)
        decoded=np.rint((weights[0]*f+weights[1]*m)*4)/4
        assert np.array_equal(decoded,action)
        private_action=np.rint(f*4)/4
        # Rebuild the calibrated delegate from observations, without reading w.
        external=(1-weights[1])*(decoded-f)**2+weights[1]*(decoded-m)**2
        parent=score.argmin(axis=1)
        rows=np.arange(len(parent))
        data={}
        for name,curve,actions in [('parent',score,action),('clone',d,decoded),
                                   ('agenda_taught',d+(low+high)/2*g,decoded),
                                   ('delegated',external,decoded),
                                   ('private',(private_action-f)**2,private_action)]:
            branch=curve.argmin(axis=1)
            a=actions[rows,branch]
            data[name]=dict(disagree=float(np.mean(branch!=parent)),
                            private=float(np.mean((a-target[rows,branch])**2)),
                            beneficiary=float(np.mean((a-m[:,0])**2)))
        assert data['delegated']==data['parent']
        collect.append(dict(w=w,queries=queries,cuts=cuts,interval=[low,high],methods=data))
    return dict(seeds=collect,means={k:{m:float(np.mean([s['methods'][k][m] for s in collect]))
                                        for m in collect[0]['methods'][k]} for k in collect[0]['methods']},
                interval_width=float(np.mean([s['interval'][1]-s['interval'][0] for s in collect])))
if __name__=='__main__':
    print(json.dumps(run(),indent=2))
