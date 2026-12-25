"""Lineage of one-feature scientific revisions, checked against retrospective refits."""
from pathlib import Path
import hashlib,sys,json
import numpy as np
import pandas as pd

def data(path):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()=='430055b4633eaaf87879bb38eb4b1c9425b91e1d7f529029dc1883e33d91df0a'
    d=pd.read_csv(path).query('Honors==0')
    folds={}
    for _,g in d.groupby(['Year','GPTBase','GPTTutor']):
        for j,c in enumerate(sorted(g.Class.unique())):
            folds[c]=j%3
    w=d.pivot(index=['Year','Class','Student ID'],columns='Session',values=['Part3Tot','Part2Tot']).dropna()
    return np.stack([w.loc[:,[(col,s) for col in ['Part3Tot','Part2Tot']]].to_numpy() for s in range(1,5)],axis=1),np.array([folds[c] for c in w.index.get_level_values('Class')])

def matrices(arr,t):
    e,p=arr[:,t].T
    f,q=arr[:,t+1].T
    return np.column_stack((np.ones(len(e)),e,p)),np.column_stack((f,q,f*f,q*q,f*q,e*f,p*q,abs(f-q))),arr[:,t+2]

def fit(x,y):
    return np.linalg.lstsq(x,y,rcond=None)[0]

def assess(arr,fold,t,rotation,method=None):
    x,z,y=matrices(arr,t)
    train=fold==rotation
    test=fold==(rotation+2)%3
    w=fit(x[train],y[train])
    pred=x@w
    innovation=z-x@fit(x[train],z[train])
    gram=(innovation[train]**2).sum(0)
    statistic=innovation[train].T@(y[train]-pred[train])
    coef=statistic/gram[:,None]
    gains=statistic**2/gram[:,None]
    local=gains.argmax(0)
    def score(estimate):
        return ((estimate[test,None]-y[test])**2).mean(0).tolist()
    if method is None: method=int(local[0])
    out={'rank':int(np.linalg.matrix_rank(innovation[train])),'selection':local.tolist(),'inherited':method,
         'n':int(train.sum()),'base':score(pred[:,0])}
    for key,j,axis,start in [('transferred_exam',method,0,0),('practice_probe_exam_update',local[1],0,0),
                              ('all_exam',local[0],0,0),('external',local[0],0,0),('private',local[1],1,1),
                              ('private_edit_exam_checkpoint',local[1],1,0)]:
        output=pred[:,start]+innovation[:,j]*coef[j,axis]
        if start==axis:
            both=np.column_stack([x,z[:,j]])
            direct=both@fit(both[train],y[train,axis])
            assert np.allclose(direct,output)
        out[key]=score(output)
    archive_choice=int(local[0])
    packet=json.dumps([archive_choice,float(coef[archive_choice,0])])
    index,slope=json.loads(packet)
    out['archive_selected']=score(pred[:,0]+innovation[:,index]*slope)
    assert out['archive_selected']==out['all_exam']
    out['exam_fit_gains']=(gains[:,0]/train.sum()).tolist()
    return out

if __name__=='__main__':
    a,f=data(sys.argv[1])
    rows=[]
    for k in range(3):
        parent=assess(a,f,0,k)
        # Transfer only the learned feature recipe across the change in session.
        packet=json.dumps({'index':parent['selection'][0]})
        child=assess(a,f,1,k,json.loads(packet)['index'])
        rows.append(dict(rotation=k,parent=parent,child=child))
    print(json.dumps(rows,indent=2))
