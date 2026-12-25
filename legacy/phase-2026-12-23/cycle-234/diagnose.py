"""Momentum, residual storage and independently supervised training events."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd

def load_data(path):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()=='430055b4633eaaf87879bb38eb4b1c9425b91e1d7f529029dc1883e33d91df0a'
    d=pd.read_csv(path).query('Honors==0')
    held=set()
    for _,group in d.groupby(['Year','GPTBase','GPTTutor']):
        held.update(sorted(group.Class.unique())[::3])
    frame=d.pivot(index=['Year','Class','Student ID'],columns='Session',values=['Part2Tot','Part3Tot']).dropna()
    fit=~frame.index.get_level_values('Class').isin(held)
    x=frame.loc[:,[(s,t) for t in (1,2) for s in ('Part2Tot','Part3Tot')]].to_numpy()
    x=np.column_stack((np.ones(len(x)),(x-x[fit].mean(0))/x[fit].std(0)))
    return x,fit,frame.index.get_level_values('Year').to_numpy(),*[frame[k].to_numpy() for k in [('Part3Tot',3),('Part3Tot',4),('Part2Tot',4)]]

def run(path):
    x,fit,grade,old,exam,practice=load_data(path)
    batches=[np.flatnonzero(fit&(grade==g)) for g in (9,10,11)]
    parent=np.linalg.lstsq(x[fit],old[fit],rcond=None)[0]
    p=len(parent);c=x[fit].mean(0);c[abs(c)<1e-12]=0
    eye=np.eye(p);beta=.6;eta=.09
    # Select queries using only pre-existing feature vectors and one readout.
    # Pivoted Gram-Schmidt maximizes new direction length at each selection.
    selected=[];basis=[c/np.linalg.norm(c)]
    for _ in range(p-1):
        residual=x-x@np.array(basis).T@np.array(basis)
        norms=np.linalg.norm(residual,axis=1);norms[~fit]=-1
        i=int(norms.argmax());selected.append(i);basis.append(residual[i]/norms[i])
    def block():return [(batches[i],False) for i in (0,1,2,1,0)*3]
    def schedule(refs):
        job=block()
        for i in refs:job += [(np.array([i]),True)]+block()
        return job
    def predict(job):
        W,U,B=np.split(np.eye(3*p),3)
        rows=[c@W]
        for ix,ref in job:
            G=x[ix].T@x[ix]/len(ix)
            U=beta*U+G@(W if ref else W-B)
            W=W-eta*U;rows.append(c@W)
        return np.array(rows)
    def simulate(job,start,vel,bias,target=exam,base=None,pulse=False):
        # Only the residual and momentum are mutable; frozen parent is carried.
        base=parent if base is None else base
        r=parent+start-base;velocity=vel.copy();trace=[c@(base+r)]
        for j,(ix,ref) in enumerate(job):
            if pulse and j in (3,8):r*=.5
            y=exam[ix] if ref else target[ix]+x[ix]@bias
            velocity=beta*velocity+x[ix].T@(x[ix]@(base+r)-y)/len(ix)
            r-=eta*velocity;trace.append(c@(base+r))
        return np.array(trace),base+r
    zeros=np.zeros(p);v=eye[1];start=np.arange(5)*.01;vel=start[::-1].copy();b=.1*np.arange(1,6)
    j0=schedule([])
    a,_=simulate(j0,start,vel,b,pulse=True)
    z,_=simulate(j0,start+v,vel,b+v,base=parent+v,pulse=True)
    assert np.max(abs(a-z))<1e-10
    histories=[]
    for k in range(5):
        job=schedule(selected[:k]);mat=predict(job)
        s=np.linalg.svd(mat,compute_uv=False)
        trace,w=simulate(job,start,vel,b);nominal,_=simulate(job,zeros,zeros,zeros)
        err=np.max(abs(trace-nominal-mat@np.r_[start,vel,b]))
        assert err<1e-10 and np.linalg.matrix_rank(mat)==11+k
        histories.append(dict(anchors=k,updates=len(job),rank=int(np.linalg.matrix_rank(mat)),replay_error=err,min_singular=s[-1]))
    def rank(refs):return int(np.linalg.matrix_rank(predict(schedule(refs))))
    assert rank(selected[:1]*4)==12
    job=schedule(selected)
    performances={}
    for name,y in [('exam',exam),('practice',practice)]:
        _,w=simulate(job,zeros,zeros,zeros,target=y)
        performances[name]=[np.mean((x[~fit]@w-target[~fit])**2) for target in (exam,practice)]
    # Test the resource floor: whole batches are unnecessary after the anchors.
    # Remove individual passive steps greedily, retaining full column rank and a
    # specified numerical tolerance; avoid asserting global time optimality.
    short=list(job)
    for i in reversed(range(len(job))):
        if not short[i][1]:
            trial=short[:i]+short[i+1:]
            if len(trial)>=14 and np.linalg.svd(predict(trial),compute_uv=False)[-1]>1e-6:short=trial
    null_trace,_=simulate(short,zeros,zeros,zeros)
    empirical_columns=[]
    for u in np.eye(3*p):
        response,_=simulate(short,*np.split(u,3))
        empirical_columns.append(response-null_trace)
    direct=np.array(empirical_columns).T
    assert np.max(abs(direct-predict(short)))<1e-12
    true=np.r_[start,vel,b]
    obs,_=simulate(short,start,vel,b)
    recovered=np.linalg.solve(direct,obs-null_trace)
    assert max(abs(recovered-true))<1e-8
    literal={}
    for name,sched in [('passive',j0),('minimal',short),('long',job)]:
        target_trace,_=simulate(sched,zeros,zeros,zeros,target=practice)
        exam_trace,_=simulate(sched,zeros,zeros,zeros)
        delta=target_trace-exam_trace
        nuisance=predict(sched)[:,:2*p]
        unexplained=delta-nuisance@np.linalg.lstsq(nuisance,delta,rcond=None)[0]
        literal[name]=float(np.sqrt(np.mean(unexplained**2)))
    return dict(literal_practice_vs_initial_state_rms=literal,
        short_unit_probe_matrix_max_error=np.max(abs(direct-predict(short))),
        short_parameter_max_error=max(abs(recovered-true)),fit=int(fit.sum()),holdout=int((~fit).sum()),momentum=beta,eta=eta,rank_progress=histories,
        repeated_anchor_rank=rank(selected[:1]*4),residual_pulse_alias_error=max(abs(a-z)),
        compressed_updates=len(short),compressed_min_singular=np.linalg.svd(predict(short),compute_uv=False)[-1],
        compressed_schedule=[('ref'+str(selected.index(ix[0])+1)) if ref else str(grade[ix[0]]) for ix,ref in short],
        held_out_mse_exam_practice=performances)
if __name__=='__main__': print(json.dumps(run(sys.argv[1]),indent=2))
