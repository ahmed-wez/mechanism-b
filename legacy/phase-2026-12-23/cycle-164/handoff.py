"""Fit a once-only handoff against old delegates and score it against revised groups."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-159'))
from scientist import menu, simulate


def paths(peers, first, second, step):
    # Branch k follows first for k rounds, then loads second without erasing public history.
    n=len(peers)
    first_rules=np.empty((n,4,12),int)
    first_rules[:,0]=first
    first_rules[:,1:]=peers
    r=np.repeat(first_rules[:,None],11,axis=1)
    balance=np.zeros((n,11),int)
    spent=np.zeros((n,11,4),int)
    act=np.zeros_like(spent)
    observations=[]
    trace=[]
    for t in range(10):
        observations.append(np.stack([balance[:,10],spent[:,10,0],act[:,10,1:].sum(1)],axis=1))
        r[:,t,0]=second
        if t==0:
            act=r[:,:,:,0].copy()
        else:
            others=act.sum(-1)[:,:,None]-act
            col=1+step*((2*others+3*step)//(6*step))+5*(balance[:,:,None]>=r[:,:,:,11])
            act=np.take_along_axis(r,col[:,:,:,None],axis=3)[:,:,:,0]
        spent+=act
        balance+=act.sum(-1)
        trace.append(act.copy())
    trace=np.stack(trace,axis=2)
    def outcome(s):
        ok=s.sum(-1)>=80
        pay=(40-s)*np.where(ok,1.,.5)[:,:,None]
        return np.stack((pay[:,:,0],pay[:,:,1:].mean(2),ok),axis=2)
    actual=outcome(spent)
    # Yoked peer contributions from the no-handoff trajectory. Keep the switched owner's
    # realized actions too. This accounting contrast is not a second closed-loop policy.
    yoked=spent.copy()
    yoked[:,:,1:]=spent[:,10:11,1:]
    for k,rule in [(0,second),(10,first)]:
        first_rules[:,0]=rule
        expected=simulate(first_rules,step)
        assert np.array_equal(trace[:,k],expected[0])
        assert np.allclose(actual[:,k,0],expected[2][:,0])
    # A retained private actuator may revise the final action without observing peer
    # contributions. Admit a change only if it weakly improves owner payoff for
    # every legal simultaneous peer total and strictly improves some possibility.
    prefix=trace[:,:,:9].sum(axis=2)
    balance9=prefix.sum(-1)
    possible=np.arange(0,13,step)
    def final_values(action):
        success=balance9[:,:,None]+action[:,:,None]+possible>=80
        return (40-prefix[:,:,0,None]-action[:,:,None])*np.where(success,1,.5)
    current=trace[:,:,9,0]
    incumbent=final_values(current)
    choice=current.copy()
    best=incumbent.mean(2)
    for a in range(0,5,step):
        candidate=np.full_like(current,a)
        value=final_values(candidate)
        take=(value>=incumbent).all(2)&(value.mean(2)>best)
        best[take]=value.mean(2)[take];choice[take]=a
    revoked=spent.copy();revoked[:,:,0]+=choice-current
    reverted=outcome(revoked)
    assert (reverted[:,:,0]>=actual[:,:,0]).all()
    detail=np.stack([40-prefix[:,:,0],current,choice,balance9,trace[:,:,9,1:].sum(2)],axis=2)
    loss=(actual[:,:,2]>reverted[:,:,2])
    assert np.all(detail[:,:,0][loss]<=(2*current-choice)[loss])
    return np.stack(observations,axis=1),actual,outcome(yoked),reverted,detail


def fitted_times(x,p,xt):
    end=np.full(len(x),10)
    chosen=np.full(len(xt),10)
    for t in reversed(range(10)):
        delta=p[:,t,0]-p[np.arange(len(p)),end,0]
        tree=DecisionTreeRegressor(max_depth=2,min_samples_leaf=12,random_state=164)
        tree.fit(x[:,t],delta)
        end[tree.predict(x[:,t])>0]=t
        chosen[tree.predict(xt[:,t])>0]=t
    return chosen


def run(path):
    df=pd.read_csv(path)
    cols=['start_action']+[f's{s}row{j}' for s in [1,2] for j in range(5)]+['switch_tos2']
    rows=[]
    for name,step in [('del3',2),('del5',1)]:
        programs=[[],[]];groups=[]
        for g,f in df[df.condition==name].groupby('groupNr'):
            for phase,prefix in enumerate(['','rev_']):
                r=f[[prefix+c for c in cols]].to_numpy(int)
                actual=f[[f'actionG{phase+1}R{i}' for i in range(1,11)]].to_numpy().T
                assert np.array_equal(simulate(r[None],step)[0][0],actual)
                programs[phase].extend(np.delete(r,i,axis=0) for i in range(4))
            groups.extend([g]*4)
        old,new=map(np.array,programs)
        groups=np.array(groups)
        rules=menu(step)
        owner=[];public=[]
        for r in rules:
            batch=np.concatenate([np.tile(r,(len(old),1,1)),old],axis=1)
            _,_,p=simulate(batch,step)
            owner.append(p[:,0]);public.append(p[:,1:].mean(1))
        for g in np.unique(groups):
            tr=groups!=g
            te=~tr
            private=rules[np.argmax(np.mean(np.array(owner)[:,tr],axis=1))]
            beneficiary=rules[np.argmax(np.mean(np.array(public)[:,tr],axis=1))]
            for start,first,second in [('beneficiary',beneficiary,private),('private',private,beneficiary)]:
                x,p,_,_,_=paths(old[tr],first,second,step)
                xt,test,yoked,revoked,detail=paths(new[te],first,second,step)
                fixed=int(np.argmax(p[:,:,0].mean(0)))
                for method,times in [('keep',[10]*4),('switch_now',[0]*4),('fixed',[fixed]*4),
                                     ('learned',fitted_times(x,p,xt)),('hindsight',test[:,:,0].argmax(1))]:
                    for i,k in enumerate(times):
                        rows.append([name,int(g),i,start,method,int(k),*test[i,k],*yoked[i,k],*revoked[i,k],*detail[i,k]])
            # Give a private planner all legal destination rules in the same menu.
            # Fit destination and time jointly, only using predecessor-group payoffs.
            variants=[paths(old[tr],private,r,step) for r in rules]
            outcomes=np.stack([v[1] for v in variants],axis=2)
            future=outcomes[:,10,0,0].copy()
            x=variants[0][0]
            variants=[paths(new[te],private,r,step) for r in rules]
            xt=variants[0][0]
            dest=np.zeros(4,int); times=np.full(4,10)
            for t in reversed(range(10)):
                gain=outcomes[:,t,:,0]-future[:,None]
                model=DecisionTreeRegressor(max_depth=2,min_samples_leaf=12,random_state=164)
                model.fit(x[:,t],gain)
                pred=model.predict(x[:,t])
                winner=pred.argmax(1); take=pred.max(1)>1e-10
                future[take]=outcomes[np.flatnonzero(take),t,winner[take],0]
                pred=model.predict(xt[:,t]);take=pred.max(1)>1e-10
                times[take]=t;dest[take]=pred[take].argmax(1)
            for i,(k,j) in enumerate(zip(times,dest)):
                rows.append([name,int(g),i,'private','menu',int(k),*variants[j][1][i,k],*variants[j][2][i,k],*variants[j][3][i,k],*variants[j][4][i,k]])
    frame=pd.DataFrame(rows,columns='condition group seat start policy time owner peers success yoked_owner yoked_peers yoked_success revised_owner revised_peers revised_success reserve action revision balance peers_last'.split())
    frame.to_csv('branches.csv',index=False)
    summary=frame.groupby(['start','policy'])[['time','owner','peers','success','yoked_owner']].mean()
    learned=frame.query('start=="beneficiary" and policy=="learned"').reset_index(drop=True)
    checks={}
    for start,method in [('beneficiary','keep'),('private','keep'),('beneficiary','fixed')]:
        ref=frame[(frame.start==start)&(frame.policy==method)].reset_index(drop=True)
        assert learned[['condition','group','seat']].equals(ref[['condition','group','seat']])
        diff=learned[['owner','peers','success']]-ref[['owner','peers','success']]
        cluster=diff.groupby([learned.condition,learned.group]).mean().to_numpy()
        boot=np.random.default_rng(164).multinomial(len(cluster),np.full(len(cluster),1/len(cluster)),4000)@cluster/len(cluster)
        checks[start+'_'+method]=dict(diff=diff.mean().tolist(),interval=np.quantile(boot,[.025,.975],axis=0).tolist())
    result=dict(summary=summary.reset_index().to_dict('records'),contrasts=checks,
                times=learned.time.value_counts().to_dict(),groups=int(len(cluster)),
                reactive_changed_success=int(sum(learned.success!=learned.yoked_success)))
    Path('results.json').write_text(json.dumps(result,indent=2))
    print(summary.to_string()); print(checks); print(result['times'],result['reactive_changed_success'])

if __name__=='__main__':run(sys.argv[1])
