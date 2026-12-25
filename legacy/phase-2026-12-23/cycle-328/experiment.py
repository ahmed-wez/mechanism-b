"""Design on g-band development stars only; evaluate on separate i-band stars."""
import sys,os,json
from itertools import product
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
old=root.parent/'cycle-327'
sys.path.insert(0,str(old))
import replay

def observations(pair):
    a,b,events=pair
    views=[replay.Scientist(s[2][:32]) for s in (a,b)]
    for model in views:
        model.predict(model.t[-1])
    records=[]
    for obs in events:
        near=[];center=[]
        for model,(now,_) in zip(views,obs):
            distance=np.abs(((np.array(model.t)-now)*model.freq+.5)%1-.5)
            near.append(np.asarray(model.y)[np.argsort(distance)[:11]])
            center.append(model.center)
        features=[]
        for k in (3,5,11):
            x,y=[s[:k] for s in near]
            dx,dy=abs(x-center[0]),abs(y-center[1])
            def vote(d):
                return np.sign(d).mean()
            features.append([vote(dy[:,None]-dx),vote(x[:,None]-y),dy.mean()-dx.mean(),x.mean()-y.mean()])
        mags=np.array([v[1] for v in obs])
        h=np.sign(np.diff(abs(mags-center))[0])
        p=np.sign(mags[0]-mags[1])
        records.append((features,h,p))
    return records

def dataset(group,band):
    lookup={s[1]:s for s in replay.stars(band)}
    rows=[];ids=[]
    for a,b,_ in group:
        if a[1] not in lookup or b[1] not in lookup:continue
        x,y=lookup[a[1]],lookup[b[1]]
        ev=replay.pair_events(x[2],y[2])
        if ev:
            rows.append(observations((x,y,ev)))
            ids.append([a[1],b[1]])
    X=np.array([r[0] for pair in rows for r in pair])
    targets=np.array([r[1:] for pair in rows for r in pair])
    groups=np.repeat(np.arange(len(rows)),list(map(len,rows)))
    return X,targets,groups,ids

def metrics(choice,y,g):
    result=.5+.5*(2*choice[:,None]-1)*y
    return np.array([np.bincount(g,weights=col)/np.bincount(g) for col in result.T]).T

def choose(X,j):
    k,f=j
    return (X[:,k,f]>0).astype(int)

def policies(X,bestH,bestP,t):
    H=choose(X,bestH);P=choose(X,bestP)
    doubt=np.abs(X[:,bestH[0],0])
    return {'incumbent':H,'private':P,'delegate':H.copy(),
            'hybrid':np.where(doubt<=t,P,H),
            'inherited':choose(X,(1,2))}
if __name__=='__main__':
    os.chdir(old)
    allpairs,_=replay.build()
    dev=dataset(allpairs[:len(allpairs)//2],1)
    test=dataset(allpairs[len(allpairs)//2:],3)
    os.chdir(root)
    X,y,g,ids=dev
    options=[list(product(range(3),fs)) for fs in ((0,2),(1,3))]
    best=[max(opts,key=lambda j:metrics(choose(X,j),y,g)[:,axis].mean()) for axis,opts in enumerate(options)]
    H=metrics(choose(X,best[0]),y,g).mean(0)
    candidates=[]
    for t in [-1,*np.unique(abs(X[:,best[0][0],0]))]:
        s=metrics(policies(X,*best,t)['hybrid'],y,g).mean(0)
        if s[0]>=H[0]-1e-12:
            candidates.append((s[1],-t,s))
    _,neg_t,score=max(candidates,key=lambda e:e[:2])
    spec={'H':best[0],'P':best[1],'threshold':float(-neg_t)}
    Path('procedure.json').write_text(json.dumps(spec))
    spec=json.loads(Path('procedure.json').read_text())
    out={}
    for label,(X,y,g,ids) in [('g_dev',dev),('i_test',test)]:
        choices=policies(X,spec['H'],spec['P'],spec['threshold'])
        values={k:metrics(v,y,g) for k,v in choices.items()}
        changed=choices['incumbent']!=choices['hybrid']
        cases={}
        for tag,mask in [('all',np.ones(len(g),bool)),('changed',changed)]:
            w=(1/np.bincount(g)[g])*mask
            if w.sum():
                cases[tag]=[float(np.average(y[:,j]*(choices['hybrid']-choices['incumbent']),weights=w)) for j in range(2)]
        out[label]=dict(pairs=len(ids),slots=len(y),changed=int(changed.sum()),delta=cases,
                        scores={k:v.mean(0).tolist() for k,v in values.items()})
        np.savez_compressed(label+'.npz',features=X,labels=y,groups=g,ids=ids,**choices)
    print(json.dumps(out,indent=2))
