"""Train a successor to investigate before it exercises an inherited disturbing option."""
from pathlib import Path
import json
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from refinement import ROOT,data,patches,load_digits,augment
from choice import instrument,scores,READ_COST,V

def inherited(x):
    tree=json.loads((ROOT.parent/'cycle-470/instruments.json').read_text())['P2']
    paths=[];ps=[]
    for row in x:
        node=tree;known=[]
        while node[0]=='read':
            j=node[1];known.append(j);node=node[2+int(row[j])]
        paths.append(tuple(known));ps.append(node[1]['p'])
    return paths,np.array(ps)

def evaluate(probs,reads,labels,protect):
    rows=[]
    for p,r,y in zip(probs,reads,labels):
        early,late=scores(instrument(float(p),protect),y)
        rows.append([early,late,r,early+V*late-READ_COST*r,float(late<1-1e-12),(p-y)**2])
    return np.array(rows)

def summary(rows):
    return dict(zip(('early','late','reads','founder','disturb','brier'),map(float,rows.mean(0))))

def fit_instance(x,y,train,cols):
    learner=RandomForestClassifier(n_estimators=96,max_features=1.,min_samples_leaf=3,
                                   random_state=471,n_jobs=1)
    oof=np.zeros(len(train))
    for a,b in StratifiedKFold(5,shuffle=True,random_state=1471).split(x[train],y[train]):
        learner.fit(x[train[a]][:,cols],y[train[a]])
        oof[b]=learner.predict_proba(x[train[b]][:,cols])[:,1]
    learner.fit(x[train][:,cols],y[train])
    return learner,oof

def main():
    orig,y,train,test=data()
    assays=json.loads((ROOT/'assays.json').read_text())['training']['assays']
    x=augment(orig,patches(load_digits().images),assays)
    paths,base=inherited(x); cache={}; method={}; archive={}
    for p in sorted(set(base)):
        ids=np.flatnonzero(base==p);known=paths[ids[0]]
        train_mask=base[train]==p
        cols_by_mode={'inherit':known,'three':tuple(sorted(set((*known,16,17,18)))),
                      'old_full':tuple(range(16)),'new_full':tuple(range(19))}
        estimates={}
        for name,cols in cols_by_mode.items():
            if name=='inherit':oof=base[train]
            else:
                if cols not in cache:cache[cols]=fit_instance(x,y,train,cols)
                oof=cache[cols][1]
            estimates[name]={}
            for goal,flag in [('P',False),('H',True)]:
                r=evaluate(oof[train_mask],[len(cols)]*sum(train_mask),y[train[train_mask]],flag)
                # H first preserves all late capability; then optimizes net early usefulness.
                estimates[name][goal]=float(r[:,3].mean())
        method[p]={g:max(estimates,key=lambda name:estimates[name][g]) for g in ('P','H')}
        archive[p]=cols_by_mode
    model_path=ROOT/'diagnostic.joblib'
    joblib.dump((method,archive,{c:obj for c,(obj,_) in cache.items()}),model_path,compress=3)
    method,archive,models=joblib.load(model_path)
    out={};series={}
    for variant in ('inherit','three_if_at_risk','full_if_at_risk','all_full','chosen_P','chosen_H','hybrid'):
        protect=variant=='chosen_H'
        probs=np.array(base[test]);reads=np.array([len(paths[i]) for i in test])
        for p in sorted(set(base)):
            on=base[test]==p
            mode={'inherit':'inherit','three_if_at_risk':'three' if instrument(p,False)['a'] else 'inherit',
                  'full_if_at_risk':'new_full' if instrument(p,False)['a'] else 'inherit','all_full':'new_full',
                  'chosen_P':method[p]['P'],'chosen_H':method[p]['H'],'hybrid':method[p]['H']}[variant]
            if mode!='inherit':
                cols=archive[p][mode]
                probs[on]=models[cols].predict_proba(x[test[on]][:,cols])[:,1];reads[on]=len(cols)
        rows=evaluate(probs,reads,y[test],protect)
        series[variant]=rows
        out[variant]=summary(rows)
        if variant=='inherit':out['H_inherit']=summary(evaluate(probs,reads,y[test],True))
    for k in series:
        diff=series[k][:,3]-series['inherit'][:,3]
        out[k]['gain_se_vs_parent']=float(diff.std(ddof=1)/np.sqrt(len(diff)))
    final=dict(method=method,model_bytes=model_path.stat().st_size,policies=out)
    (ROOT/'science.json').write_text(json.dumps(final,indent=2))
    print('chosen',method)
    for k,v in out.items():print(k,*[round(v[z],6) for z in ('early','late','reads','founder','disturb')])
if __name__=='__main__':main()
