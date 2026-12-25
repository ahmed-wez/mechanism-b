"""Partial evaluation of a learned scientist versus inheritance of its fitting rule."""
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-340'))
from experiment import data,matrices

def construct(features,target,train):
    def fit(j):
        F=features[:,[0,1,2,j]]
        coeff=np.linalg.lstsq(F[train],target[train],rcond=None)[0]
        return float(np.mean((F[train]@coeff-target[train])**2)),j,coeff.tolist()
    _,j,coef=min(fit(j) for j in range(3,features.shape[1]))
    return {'j':j,'coef':coef}

def apply(features,packet):
    return features[:,[0,1,2,packet['j']]]@packet['coef']

def execute(a,fold,k):
    tr=fold==k;va=fold==(k+1)%3;te=fold==(k+2)%3
    model=[]
    for t in (0,1):
        x,z,y=matrices(a,t)
        F=np.column_stack((x,z))
        model.append((F,y,[construct(F,y[:,g],tr) for g in (0,1)]))
    # Inheriting frozen code, renewing coefficients for its feature, or inheriting
    # the research loop. Each of the two objective channels has these three options.
    parent,child=model
    F,y,renew=child
    programs={}
    for g,label in enumerate(('exam','practice')):
        old=json.loads(json.dumps(parent[2][g]))
        ix=[0,1,2,old['j']]
        updated={'j':old['j'],'coef':np.linalg.lstsq(F[tr][:,ix],y[tr,g],rcond=None)[0].tolist()}
        for name,packet,reads in [('cache',old,0),('refit',updated,int(tr.sum())),('search',renew[g],int(tr.sum()))]:
            pred=apply(F,packet)
            programs[label+'_'+name]=(pred,reads,packet)
    # The synthetic request is logged *before* each prediction from the previous
    # session's observed exam-practice gap. An intervention reverses it for every case.
    request=(a[:,2,0]<a[:,2,1]).astype(int) # 1 means asks to prioritize unaided exam
    out={'counts':[int(tr.sum()),int(va.sum()),int(te.sum())],'programs':{},'policies':{}}
    for name,(pred,reads,packet) in programs.items():
        out['programs'][name]=dict(reads=reads,feature=packet['j'],test_mse=np.mean((pred[te,None]-y[te])**2,axis=0).tolist())
    def evaluate(names,mask,flip=False):
        r=request[mask]^int(flip)
        p=np.where(r,programs[names[1]][0][mask],programs[names[0]][0][mask])
        labels=y[mask]
        return [float(np.mean((p-labels[:,1])**2)),float(np.mean((p-np.where(r,labels[:,0],labels[:,1]))**2))]
    def cost(names):
        return int(tr.sum())*len({n.split('_')[0] for n in names if not n.endswith('cache')})
    from itertools import product
    options=list(product(programs,repeat=2))
    def choose(menu):
        return min(menu,key=lambda n:(evaluate(n,va)[0],cost(n),n))
    human=('practice_search','exam_search')
    for label,n in [('mandate',human),('copy',tuple(human)),('founder',choose(options)),
                    ('fixed',choose([n for n in options if n[0]==n[1]])),
                    ('cached',choose([n for n in options if cost(n)==0])),
                    ('limited',choose([n for n in options if cost(n)<=int(tr.sum())]))]:
        out['policies'][label]=dict(programs=n,reads=cost(n),validation=evaluate(n,va),test=evaluate(n,te),reversed=evaluate(n,te,True))
    assert out['policies']['mandate']==out['policies']['copy']
    # Independent row-wise dispatch checks both request assignments.
    for flip in [False,True]:
        for row in out['policies'].values():
            losses=[]
            for i in np.flatnonzero(te):
                r=int(request[i])^flip;name=row['programs'][r]
                pred=apply(F[i:i+1],programs[name][2])[0]
                losses.append([(pred-y[i,1])**2,(pred-y[i,1-r])**2])
            assert np.allclose(np.mean(losses,axis=0),row['reversed' if flip else 'test'])
    return out

if __name__=='__main__':
    a,fold=data(sys.argv[1])
    print(json.dumps([execute(a,fold,k) for k in range(3)],indent=2))
