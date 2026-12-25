"""Feedback-preserving successor compilation on sequential research panels."""
import hashlib,json,sys
from itertools import permutations
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

def panels(n,count,rng):
    seq=set()
    while len(seq)<count:seq.add(tuple(sorted(rng.choice(n,3,replace=False).tolist())))
    return sorted(seq)

def fit(x,y):return np.linalg.lstsq(x,y,rcond=None)[0]
def make_updater(x,regularity,mode,step=1.):
    if mode=='frozen':return lambda b,i,y:b
    scale=np.diag([1.,0.,0.]) if mode=='intercept' else np.linalg.inv(regularity)
    def update(b,i,y):
        v=scale@x[i]
        return b+step*np.outer(v,y-x[i]@b)/(1+x[i]@v)
    return update

def run(path,local):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()=='430055b4633eaaf87879bb38eb4b1c9425b91e1d7f529029dc1883e33d91df0a'
    d=pd.read_csv(path).query('Honors==0')
    foldof={c:i%3 for _,g in d.groupby(['Year','GPTBase','GPTTutor']) for i,c in enumerate(sorted(g.Class.unique()))}
    w=d.pivot(index=['Year','Class','Student ID'],columns='Session',values=['Part2Tot','Part3Tot']).dropna()
    cl=w.index.get_level_values('Class').to_numpy();fold=np.array([foldof[c] for c in cl])
    y=[w.loc[:,[('Part3Tot',s),('Part2Tot',s)]].to_numpy() for s in range(1,5)]
    x=[np.column_stack((np.ones(len(w)),v)) for v in y]
    out=[]
    for k in range(3):
        train=fold==k;pool=fold==(k+1)%3;ev=fold==(k+2)%3
        # Sufficient shared information: two regression heads. A fixed scientific
        # objective t chooses which prediction to investigate (lowest score first).
        old=fit(x[0][train],y[1][train])
        gram=x[1][train].T@x[1][train]/sum(train)
        modes=('frozen','intercept','linear')
        scores={};steps={}
        for mode in modes:
            repair=make_updater(x[1],gram,mode)
            err=0.;linear=0.;quad=0.
            for i in np.flatnonzero(train):
                others=train&(cl!=cl[i]) if not local else train&(cl==cl[i])&(np.arange(len(cl))!=i)
                if not others.any():continue
                new=repair(old,i,y[2][i])
                residual=y[2][others]-x[1][others]@old
                change=x[1][others]@(new-old)
                err+=np.mean(residual**2);linear+=np.mean(residual*change);quad+=np.mean(change**2)
            step=float(np.clip(linear/quad,0,1)) if quad and local else 1.
            steps[mode]=step
            scores[mode]=(err-2*step*linear+step*step*quad)/sum(train)
        learned=min(scores,key=scores.get)
        initial=fit(x[1][train],y[2][train])
        regularity=x[2][train].T@x[2][train]/sum(train)
        ids=np.flatnonzero(pool)
        rng=np.random.default_rng(241+k)
        if local:
            trials=[]
            for classroom in sorted(set(cl[ev])):
                cc=np.flatnonzero(cl==classroom)
                if len(cc)<4:continue
                for triple in panels(len(cc),min(64,len(cc)*(len(cc)-1)*(len(cc)-2)//6),rng):
                    panel=cc[list(triple)];trials.append((panel,np.setdiff1d(cc,panel)))
        else:
            trials=[(ids[list(t)],np.flatnonzero(ev)) for t in panels(len(ids),512,rng)]
        modes_out={}
        for mode in modes:
            update=make_updater(x[2],regularity,mode,steps[mode])
            totals={};split=changes=reactive=0;maxerr=0.;min_side_gain=float('inf')
            coeffs=(0.,.25,.5)
            for panel,evaluate in trials:
                def visit(target):
                    b=initial;left=list(panel);steps=[]
                    mix=np.array([1-target,target])
                    for t in range(2):
                        i=left.pop(int(np.argmin(np.round(x[2][left]@b@mix,10))))
                        if t==1:
                            alt=[j for j in panel if j!=steps[0]]
                            unchanged=alt[int(np.argmin(np.round(x[2][alt]@initial@mix,10)))]
                        steps.append(i);b=update(b,i,y[3][i])
                    return tuple(steps),x[2][evaluate]@b@mix,(steps[1]!=unchanged),b
                history=[visit(t) for t in coeffs]
                ps=[a[0] for a in history];labels=y[3][evaluate]
                full=np.array([a[1] for a in history])
                risk=lambda v:np.mean((v[:,None]-labels)**2,axis=0)
                rand=np.mean([risk(v) for v in full],axis=0)
                cond=np.zeros(2);within=0.
                for pathkey in set(ps):
                    ix=[j for j,pp in enumerate(ps) if pp==pathkey]
                    # Survivor rules share the entire acquired record and hence the fit.
                    b=history[ix[0]][3];t=np.mean([coeffs[j] for j in ix])
                    fused=x[2][evaluate]@b@np.array([1-t,t])
                    assert np.allclose(fused,full[ix].mean(0),atol=1e-12,rtol=0)
                    cond+=len(ix)/3*risk(fused)
                    within+=len(ix)/3*np.var(full[ix],axis=0).mean()
                # A controller with no latent child chooses an action according
                # to surviving weight, then updates that same surviving set.
                def replay(b,left,survive,path,weight):
                    if len(path)==2:
                        assert abs(weight-ps.count(tuple(path))/3)<1e-12
                        t=sum(survive)/len(survive)
                        return weight*risk(x[2][evaluate]@b@np.array([1-t,t]))
                    branches={}
                    for t in survive:
                        val=x[2][left]@b@np.array([1-t,t])
                        i=left[int(np.argmin(np.round(val,10)))]
                        branches.setdefault(i,[]).append(t)
                    return sum(replay(update(b,i,y[3][i]),[j for j in left if j!=i],child,path+[i],weight*len(child)/len(survive))
                               for i,child in branches.items())
                assert np.allclose(replay(initial,list(panel),coeffs,[],1.),cond,atol=1e-12,rtol=0)
                maxerr=max(maxerr,np.max(abs(rand-cond-within)))
                # Does deploying the mean rule up front preserve the lottery over paths?
                changes+=sum(p!=ps[1] for p in ps)/3
                split+=len(set(ps))>1;reactive+=sum(a[2] for a in history)/3
                private=visit(1.)
                rand_site=np.zeros(2)
                for i,j in permutations(panel,2):
                    twice=update(update(initial,i,y[3][i]),j,y[3][j])
                    rand_site+=risk(x[2][evaluate]@twice[:,0])/6
                for name,val in [('sample',rand),('conditional',cond),('early_mean',risk(full[1])),
                                 ('targeted_H',risk(full[0])),('direct_P',risk(private[1])),
                                 ('random_sites_H',rand_site),('no_measurement_H',risk(x[2][evaluate]@initial[:,0]))]:
                    if name not in totals:totals[name]=np.zeros(2)
                    totals[name]+=val
                min_side_gain=min(min_side_gain,float(min(rand-cond)))
            assert maxerr<1e-12
            modes_out[mode]=dict(risks={n:(v/len(trials)).tolist() for n,v in totals.items()},
                split_panels=split,early_mean_path_tv=changes/len(trials),second_choice_responds=reactive/len(trials),
                worst_panel_gain=min_side_gain,identity_error=maxerr)
        out.append(dict(training=scores,steps=steps,chosen=learned,panel_count=len(trials),modes=modes_out))
    return out
if __name__=='__main__':
    with threadpool_limits(1):print(json.dumps({key:run(sys.argv[1],val) for key,val in [("cross",False),("local",True)]},indent=2))
