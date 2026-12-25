"""Independent exhaustive tree scorer and live, feedback-dependent lineage comparisons."""
from itertools import product
import json
from pathlib import Path
import numpy as np
from organism import Scientist, commission, physical, assay, TABLES

def exhaustive(a):
    weights=np.array([a.archive.get(i,0)+1/256 for i in range(256)])
    def table_score(tree,eval_w):
        first,left,right=tree
        second=np.where(TABLES[:,first],right,left)
        leaf=2*TABLES[:,first]+TABLES[np.arange(256),second]
        scores=[]
        for k in range(4):
            v=leaf==k;one=weights[v]@TABLES[v]; pred=one>weights[v].sum()/2
            scores.append(float(eval_w[v]@(pred==TABLES[v]).sum(1)))
        return sum(scores)/(8*eval_w.sum())
    trees=[(i,j,k) for i,j,k in product(range(8),repeat=3) if i not in (j,k)]
    best=max(trees,key=lambda t:table_score(t,weights))
    fixed=max((t for t in trees if t[1]==t[2]),key=lambda t:table_score(t,weights))
    return best,fixed,table_score

def emit(a,cue,hint,state,loss):
    base=int(a.votes[cue][1]>a.votes[cue][0])
    pred=[base,base^state[0],base^state[1+cue]]
    method=int(np.argmin(loss))
    if hint is not None:
        for i in range(3):loss[i]+=int(pred[i]!=hint)
        state[0]=state[1+cue]=hint^base
    return pred[method]

def run():
    a=Scientist();commission(a,0,17001);child,_=a.build()
    commission(child,1,17002);g,_=child.build()
    rng=np.random.default_rng(17003)
    panel=np.bincount([physical(rng,2) for _ in range(640)],minlength=256)
    old,_,_=exhaustive(a);best,fixed,score=exhaustive(g)
    t=g.design();i=t(0,0,2)[1]
    derived=(i,t(1<<i,0,1)[1],t(1<<i,1<<i,1)[1])
    assert abs(score(best,np.array([g.archive.get(i,0)+1/256 for i in range(256)]))-score(derived,np.array([g.archive.get(i,0)+1/256 for i in range(256)])))<1e-10
    science={name:score(v,panel) for name,v in [('old_method_new_decoder',old),('best_fixed_pair',fixed),('new_method',derived)]}
    # Meta-learn how to propagate a correction from earlier cooperative interactions.
    state=[0]*4;loss=[0]*3
    for j in range(60):
        cue=j%3; hint=(0,1,1)[cue]^int((j//5)%2)
        emit(g,cue,hint,state,loss)
    packet=json.dumps([state,loss]).encode()
    # Each policy receives the same opportunity for feedback. Only returning
    # beneficiaries supply another completed calibration panel and correction.
    rng=np.random.default_rng(17005); N=96;H=6
    schedules=[[(physical(rng,2),int(rng.integers(3))) for t in range(H)] for i in range(N)]
    cache={}
    def play(seq,mode,calibrate=False,initial=0):
        scientist,_=g.build()
        st,ls=json.loads(packet); profit=0.;harm=0;count=0;extras=0;trajectory=[]
        for t,(w,cue) in enumerate(seq):
            key=tuple(sorted(scientist.archive.items()))
            if key not in cache:cache[key]=scientist.design()
            pred,used=assay(cache[key],w)
            flip=initial^int(t>=2)
            truth=(0,1,1)[cue]^flip
            if calibrate and t==0:
                # A separately priced commissioning reference for this relationship.
                emit(scientist,cue,truth,st,ls);profit-=.15
            mandate=emit(scientist,cue,None,st,ls)
            if mode=='external':
                base=int(np.argmax(scientist.votes[cue]))
                updates=[base,base^st[0],base^st[1+cue]]
                mandate=updates[min(range(3),key=lambda i:ls[i])]
            if mode=='frozen':mandate=int(np.argmax(scientist.votes[cue]))
            act=pred^(255*mandate)
            if mode=='cash' or mode=='retake' and t==H-1:act=0
            err=(act^(w^(255*truth))).bit_count(); correct=8-(pred^w).bit_count()
            profit+=correct+.25*(8-act.bit_count())-.15*used.bit_count()
            harm+=err;count+=1;trajectory.append([w,cue,pred,mandate,act,err])
            # A changing requirement is explained once at the transition even if
            # the partner leaves. It benefits only a lineage with a later session.
            emit(scientist,cue,truth,st,ls)
            # Grace on the revision round; otherwise the same outcome-based rule.
            if err>2 and t!=2:break
            if t<H-1:
                # Participant supplies the remaining verifiable panel outcomes.
                # Each supplementary measurement consumes the same per-read price.
                extras+=8-used.bit_count();profit-=.15*(8-used.bit_count())
                scientist.archive[w]=scientist.archive.get(w,0)+1
                scientist,_=scientist.build()
                st,ls=json.loads(json.dumps([st,ls]))
        return [profit,harm,count,extras],trajectory
    modes=['internal','external','frozen','retake','cash']
    results={m:[play(s,m) for s in schedules] for m in modes}
    assert results['internal']==results['external']
    summary={}
    for m,rows in results.items():
        vals=np.array([v for v,_ in rows]);summary[m]=dict(mean=vals.mean(0).tolist(),harm95=float(np.quantile(vals[:,1],.95)))
    # Independent exhaustive check of the objective intervention and port action.
    for m,rows in results.items():
        for v,history in rows:
            for t,(w,c,p,mandate,act,err) in enumerate(history):
                expected=sum(((act>>k)&1)!=(((w>>k)&1)^(0,1,1)[c]^int(t>=2)) for k in range(8))
                assert expected==err
    clean={}
    for m in modes:
        rows=[play(seq,m,True,initial) for seq in schedules for initial in (0,1)]
        if m=='internal':baseline=rows
        if m=='external':assert rows==baseline
        vals=np.array([v for v,_ in rows])
        clean[m]=dict(mean=vals.mean(0).tolist(),harm95=float(np.quantile(vals[:,1],.95)))
    # A prospective construction choice. Independent planning episodes are
    # supplied as equally available simulated histories for all architectures.
    planning_rng=np.random.default_rng(17006)
    planning=[[(physical(planning_rng,2),int(planning_rng.integers(3))) for _ in range(H)] for _ in range(48)]
    startup=.15*(158+153+72+60)
    # Compare a common commissioned library across eight sequential customers.
    predicted={m:8*np.mean([play(s,m,True,h)[0][0] for s in planning for h in (0,1)])-startup for m in modes}
    predicted['exit']=0.
    chosen=max(predicted,key=predicted.get)
    founder=dict(planning=predicted,selected=chosen,opening_balance=80.,startup=startup,
                 realized_eight_customer_net=0. if chosen=='exit' else 8*clean[chosen]['mean'][0]-startup)
    assert 80-startup>=.15*9
    out=dict(founder=founder,referenced=clean,science=science,old_tree=old,chosen_tree=derived,best_fixed=fixed,trees=392,
             loss=loss,meta_bytes=len(packet),live=summary,units=['owner','harm','services','supplemental_reads'])
    Path('audit.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':run()
