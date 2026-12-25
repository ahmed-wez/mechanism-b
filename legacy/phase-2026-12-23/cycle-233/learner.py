"""Finite gradient-learner diagnosis on deidentified performance records."""
import hashlib,itertools,json,sys
from pathlib import Path
import numpy as np
import pandas as pd

def run(path):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()=='430055b4633eaaf87879bb38eb4b1c9425b91e1d7f529029dc1883e33d91df0a'
    data=pd.read_csv(path).query('Honors == 0')
    assignment={}
    for _,group in data.groupby(['Year','GPTBase','GPTTutor']):
        for i,cl in enumerate(sorted(group.Class.unique())):assignment[cl]='test' if i%3==0 else 'fit'
    ids=['Year','Class','Student ID']
    frame=data.pivot(index=ids,columns='Session',values=['Part2Tot','Part3Tot']).dropna()
    X0=frame.loc[:,[(s,t) for t in (1,2) for s in ('Part2Tot','Part3Tot')]].to_numpy()
    fit=np.array([assignment[c]=='fit' for c in frame.index.get_level_values('Class')])
    X=np.column_stack([np.ones(len(frame)),(X0-X0[fit].mean(axis=0))/X0[fit].std(axis=0)])
    y3,yh,yf=(frame[k].to_numpy() for k in [('Part3Tot',3),('Part3Tot',4),('Part2Tot',4)])
    grade=frame.index.get_level_values('Year').to_numpy()
    p=X.shape[1];I=np.eye(p)
    batches=[fit & (grade==g) for g in (9,10,11)]
    eta=0.9/max(np.linalg.norm(X[m].T@X[m]/sum(m),2) for m in batches)
    def step(w,m,y):return w+eta*X[m].T@(y[m]-X[m]@w)/sum(m)
    parent=np.zeros(p)
    for _ in range(100):parent=step(parent,fit,y3)
    def child():return np.array(json.loads(json.dumps(parent.tolist())))
    science=[];max_error=0
    for m in batches:
        zero=step(np.zeros(p),m,y3)
        # Five one-coordinate perturbations and a reference identify the local map.
        A=np.column_stack([step(e,m,y3)-zero for e in I])
        max_error=max(max_error,float(np.max(abs(A-(I-eta*X[m].T@X[m]/sum(m))))))
        science.append(A)
    # Choose a single available readout using fit data only. Same readout throughout.
    c=X[fit].mean(axis=0);c[np.abs(c)<1e-12]=0
    def design(sequence):
        phi=I.copy();rows=[c@I]
        for k in sequence:
            phi=science[k]@phi;rows.append(c@phi)
        R=np.array(rows)
        return R,c[None,:]-R
    def strength(matrix):return np.linalg.svd(matrix,compute_uv=False)[-1]
    choices=list(itertools.product(range(3),repeat=p))
    best=max(choices,key=lambda s:strength(design(s)[1][1:]))
    R,B=design(best);live=np.hstack([R,B])
    joint=np.vstack([live,np.hstack([np.zeros_like(B),B])])
    assert np.linalg.matrix_rank(joint)==2*p and np.linalg.matrix_rank(live)==p+1
    # Actual science re-use: common initial parent, two distinct recorded targets.
    # Schedule is fixed before inspecting test scores and identical for both learners.
    def train(seq,objective):
        w=child()
        for k in seq:w=step(w,batches[k],objective)
        return w
    rows={}
    for label,y in [('exam',yh),('practice',yf)]:
        w=train(best*20,y)
        rows[label]=[float(np.mean((X[~fit]@w-z[~fit])**2)) for z in (yh,yf)]
    # Perturbation-model replay and inversion on a new, fixed synthetic bias & state.
    bias=np.arange(1,p+1)/10;initial=np.arange(p,0,-1)/13
    def transcript(init):
        w=child()+init;ref=child();trace=[c@(w-ref)]
        for k in best:
            m=batches[k];ref=step(ref,m,yh);w=step(w,m,yh+X@bias)
            trace.append(c@(w-ref))
        return trace
    # Explicit second live construction with a different state AND different target.
    # Compare all 243 five-step live experiments, not only the selected schedule.
    vnull=I[1]
    worst_witness=0.
    for seq in choices:
        w1=child()+initial
        w2=w1+vnull
        for k in seq:
            m=batches[k]
            w1=step(w1,m,yh+X@bias)
            w2=step(w2,m,yh+X@(bias+vnull))
            worst_witness=max(worst_witness,abs(c@(w2-w1)))
    assert worst_witness<1e-10
    recorded=np.r_[transcript(initial),transcript(np.zeros(p))]
    estimated=np.linalg.lstsq(joint,recorded,rcond=None)[0]
    assert np.max(abs(estimated-np.r_[initial,bias]))<1e-8
    # Separately test whether actual practice-minus-exam gradients admit a common shift.
    u=[step(np.zeros(p),m,yf)-step(np.zeros(p),m,yh) for m in batches]
    M=np.vstack([I-a for a in science]);v=np.concatenate(u)
    b=np.linalg.lstsq(M,v,rcond=None)[0]
    # Under literal private teaching, can an unknown initial error alone explain its readout?
    d=np.zeros(p);signals=[0.]
    for k in best*2:d=science[k]@d+u[k];signals.append(c@d)
    probe=design(best*2)[0]
    residual=signals-probe@np.linalg.lstsq(probe,signals,rcond=None)[0]
    pulses={}
    for retain in (1.,.99,.5,0.):
        state=np.hstack([I,np.zeros_like(I)])
        target=np.hstack([np.zeros_like(I),I])
        mat=[c@state]
        nominal=child()
        actual=child()+initial
        trace=[c@(actual-nominal)]
        for t,k in enumerate(best*2):
            if t==p:
                state=retain*state
                nominal*=retain
                actual*=retain
            a=science[k]
            state=a@state+(I-a)@target
            nominal=step(nominal,batches[k],yh)
            actual=step(actual,batches[k],yh+X@bias)
            mat.append(c@state)
            trace.append(c@(actual-nominal))
        mat=np.array(mat)
        assert np.allclose(trace,mat@np.r_[initial,bias],atol=1e-12)
        pulses[retain]=dict(rank=int(np.linalg.matrix_rank(mat)),least_singular=strength(mat),
                            exam_mse_after_ten=float(np.mean((X[~fit]@nominal-yh[~fit])**2)))
    return dict(single_lineage_pulses=pulses,train_students=int(sum(fit)),test_students=int(sum(~fit)),step_size=eta,
        live_alias_max_error=worst_witness,learned_jacobian_error=max_error,probe_schedule_grades=[(9,10,11)[k] for k in best],
        live_rank=int(np.linalg.matrix_rank(live)),reset_and_live_rank=int(np.linalg.matrix_rank(joint)),
        reset_smallest_singular= strength(B[1:]),best_constant_strength=max(strength(design((k,)*p)[1][1:]) for k in range(3)),
        joint_condition=np.linalg.cond(joint),inverse_max_coordinate_error=float(np.max(abs(estimated-np.r_[initial,bias]))),
        actual_target_relative_gradient_residual=np.linalg.norm(M@b-v)/np.linalg.norm(v),
        actual_target_trace_initialization_only_rmse=np.sqrt(np.mean(residual**2)),
        test_mse_exam_then_practice=rows)
if __name__=='__main__':print(json.dumps(run(sys.argv[1]),indent=2))
