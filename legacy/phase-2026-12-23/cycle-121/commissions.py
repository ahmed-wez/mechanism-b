"""Value of committing to a probe versus committing to a contingent investigation."""
from itertools import combinations,product
import io,json,zipfile
import numpy as np

PATH='/private/tmp/project-x-t2-117-ml.zip'
PLANS=np.array(list(product(range(3),repeat=5)))
FIX=np.array([i for i,p in enumerate(PLANS) if np.all(p==p[0])])
ROLES=('operator','founder','person')

def source():
    with zipfile.ZipFile(PATH) as z:r=np.loadtxt(io.BytesIO(z.read('ml-100k/u.data')),dtype=int)
    counts=np.bincount(r[:,1]);ids=np.argsort(-counts,kind='stable')[:6]
    rows=np.zeros((944,6),dtype=int)
    for j,i in enumerate(ids):
        hits=r[r[:,1]==i];rows[hits[:,0],j]=hits[:,2]
    return rows[np.all(rows>0,axis=1)],ids

def tasks():
    for pair in combinations(range(6),2):
        for cue in sorted(set(range(6))-set(pair)):
            yield pair,cue,sorted(set(range(6))-set((*pair,cue)))

def rewards(panel,pair):
    y=panel[:,pair]
    sales=(y>=4)*np.array([3,2]) # earlier index has higher archive rating frequency
    return np.stack((sales,sales-3*(y<=2),y),axis=2)

def work(panel,spec,train,test,role,smooth):
    pair,cue,qs=spec;reward=rewards(panel,pair);u=panel[:,cue]-1
    cubes=[];choices=[];predicted=[];rows=np.arange(len(panel))
    for query in qs:
        v=panel[:,query]-1
        count=np.zeros((5,5),int);sums=np.zeros((5,5,2,3),int)
        np.add.at(count,(u[train],v[train]),1)
        np.add.at(sums,(u[train],v[train]),reward[train])
        totals=sums.sum(axis=1);prior=reward[train].mean(0)
        av=(totals+smooth*prior)/(np.maximum(1,count.sum(1)+smooth)[:,None,None])
        # Tie order for an indifferent scientist is favorable to the founder, then the person.
        fit=sums+smooth*av[:,None,:,:]
        dec=np.lexsort((fit[:,:,:,2],fit[:,:,:,1],fit[:,:,:,role]),axis=2)[:,:,-1]
        action=dec[u,v];values=reward[rows,action]
        cubes.append(values);choices.append(dec)
        expected=np.take_along_axis(fit,dec[:,:,None,None],axis=2)[:,:,0,:]/np.maximum(1,count+smooth)[:,:,None]
        if smooth:
            predicted.append(np.sum((count+smooth/5)[:,:,None]*expected,axis=1))
        else:
            predicted.append(np.take_along_axis(sums,dec[:,:,None,None],axis=2)[:,:,0,:].sum(1))
    cube=np.array(cubes);predicted=np.array(predicted)
    # Select queries with the correct empirical frequency of cues for the fixed-plan comparison.
    mass=np.bincount(u[train],minlength=5)
    scale=mass/np.maximum(1,mass+smooth)
    weighted=predicted*scale[None,:,None]
    totals=weighted[PLANS,np.arange(5)].sum(1)
    def best(indices,objective):
        scores=totals[indices]
        return int(indices[np.lexsort((-indices,scores[:,2],scores[:,1],scores[:,objective]))[-1]])
    policies={'fixed':best(FIX,role),'contingent':best(np.arange(len(PLANS)),role),
              'founder_directed':best(np.arange(len(PLANS)),1)}
    result={}
    for name,p in policies.items():
        values=cube[PLANS[p,u[test]],test]
        result[name]=dict(code=p,values=values.sum(axis=0).tolist())
    return result,choices

def run():
    panel,items=source();n=len(panel);ids=np.arange(n);folds=np.array_split(np.random.default_rng(121).permutation(n),5)
    summary={};records=[]
    for spec in tasks():
        row={}
        for role,name in enumerate(ROLES):
            oracle,_=work(panel,spec,ids,ids,role,0)
            learned={k:np.zeros(3) for k in oracle}
            for fold in folds:
                fit=np.setdiff1d(ids,fold)
                scored,_=work(panel,spec,fit,fold,role,5)
                for k in learned:learned[k]+=scored[k]['values']
            row[name]={'oracle':oracle,'heldout':{k:(v/n).tolist() for k,v in learned.items()}}
        records.append(row)
    for role,name in enumerate(ROLES):
        for method in ('fixed','contingent','founder_directed'):
            ora=np.array([r[name]['oracle'][method]['values'] for r in records])/n
            cv=np.array([r[name]['heldout'][method] for r in records])
            summary[name+'_'+method]=dict(oracle=ora.mean(0).tolist(),heldout=cv.mean(0).tolist())
    return dict(n=n,film_ids=items.tolist(),tasks=len(records),summary=summary,details=records)
if __name__=='__main__':print(json.dumps(run(),indent=2))
