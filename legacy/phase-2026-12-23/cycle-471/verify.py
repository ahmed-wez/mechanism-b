"""Replay the chosen private successor using independent physical operator matrices."""
from science import ROOT,data,load_digits,patches,augment,inherited,instrument,READ_COST
from pathlib import Path
import importlib.util
import joblib,json,numpy as np
mod=importlib.util.spec_from_file_location('operator_audit',ROOT.parent/'cycle-470/audit.py')
prior=importlib.util.module_from_spec(mod);mod.loader.exec_module(prior)
x,y,tr,te=data()
assays=json.loads((ROOT/'assays.json').read_text())['training']['assays']
raw=patches(load_digits().images);obs=augment(x,raw,assays)
paths,initial=inherited(x)
method,parameters,models=joblib.load(ROOT/'diagnostic.joblib')
new=[];old=[]
for i in te:
    p=initial[i];mode=method[p]['P'];cols=parameters[p][mode]
    prob=p if mode=='inherit' else models[cols].predict_proba(obs[i:i+1,cols])[0,1]
    for rows,pr,n in ((new,prob,len(cols)),(old,p,len(paths[i]))):
        e,l=prior.physical(instrument(pr,False),int(y[i]))
        rows.append([e,l,e+4*l-n*READ_COST,(pr-y[i])**2])
new=np.array(new);old=np.array(old)
saved=json.loads((ROOT/'science.json').read_text())['policies']['chosen_P']
assert np.allclose(new.mean(0),[saved[k] for k in ('early','late','founder','brier')])
print('paired changes (early,late,founder,Brier)',np.mean(new-old,0))
print('physical expected late errors across the held-out set',sum(1-old[:,1]),sum(1-new[:,1]))
