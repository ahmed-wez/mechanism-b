"""Transfer the selected MovieLens one-rating rule to randomly elicited coat ratings."""
import hashlib,io,json,sys,zipfile
from pathlib import Path
import numpy as np

def data_for(users,labels,history,mean,slope,pop,seed):
    rows=[]
    for u in users:
        rng=np.random.default_rng(seed+int(u));ids=rng.permutation(np.flatnonzero(labels[u]))
        for i,j in zip(ids[::2],ids[1::2]):
            h=np.flatnonzero(history[u]);h=h[(h!=i)&(h!=j)]
            k=h[np.argmax(np.maximum(abs(slope[i,h]),abs(slope[j,h])))]
            delta=(slope[i,k]-slope[j,k])*(history[u,k]-mean[k])
            rows.append((mean[i]-mean[j],delta,labels[u,i],labels[u,j],pop[i]-pop[j],u))
    return np.array(rows).T

def run(path):
    with zipfile.ZipFile(path) as z:
        train,test=[np.loadtxt(io.BytesIO(z.read('coat/'+s+'.ascii'))) for s in ('train','test')]
    folds=np.array_split(np.random.default_rng(117).permutation(len(train)),5)
    rule=json.load(open('contrast.json'))
    idx=rule['methods'].index(rule['chosen']);assert rule['chosen']=='covariance_relevance'
    inherited=rule['parent_slopes'][idx];network=[];refs=[]
    for k,users in enumerate(folds):
        tune=folds[(k+1)%5]; archive=np.concatenate([folds[(k+j)%5] for j in (2,3,4)])
        x=train[archive];seen=(x>0).astype(float);n=seen.sum(0)
        mu=(x.sum(0)+12*x[x>0].mean())/(n+12)
        residual=(x-mu)*seen;assoc=(residual.T@residual)/(seen.T@(residual**2)+12)
        p=np.log1p(n)/np.log1p(n.max())
        base,d,a,b,_,_=data_for(tune,train,train,mu,assoc,p,117)
        direct=float(d@(a-b-base)/max(d@d,1e-12));refs.append(direct)
        base,d,a,b,dp,u=data_for(users,test,train,mu,assoc,p,117)
        scores=[base,base+inherited*d,base+direct*d,dp,np.where(dp==0,base+inherited*d,dp)]
        network.append(np.column_stack((a,b,dp,u,*scores)))
    a,b,dp,u,*scores=np.concatenate(network).T
    means={};arrs=[];rng=np.random.default_rng(117)
    boot=rng.integers(len(train),size=(3000,len(train)))
    for name,est in zip(('item_mean','inherited','rebuilt','external_private','tiebreak'),scores):
        m=(np.sign(est)+1)/2;v=b+m*(a-b);arrs.append(v)
        diff=v-arrs[0];cnt=np.bincount(u.astype(int));ds=np.bincount(u.astype(int),weights=diff)
        samples=ds[boot].sum(1)/cnt[boot].sum(1)
        means[name]=dict(stars=float(v.mean()),private_regret=float(np.mean(np.maximum(dp,0)-m*dp)),
                preference_accuracy=float(np.mean((1+np.sign(est[a!=b])*np.sign((a-b)[a!=b]))/2)),
                star_diff_from_item_mean=float(diff.mean()),interval=np.quantile(samples,[.025,.975]).tolist())
    ceiling=np.where(dp==0,np.maximum(a,b),np.where(dp>0,a,b))
    return dict(zip_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),pairs=len(a),users=len(train),
                archive_users_per_fold=len(archive),cal_users_per_fold=len(tune),direct_scales=refs,
                copied_scale=inherited,ratings_tie=int((a==b).sum()),popularity_tie=int((dp==0).sum()),
                zero_cost_hindsight_bound=float(ceiling.mean()),results=means)
if __name__=='__main__':
    path=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/private/tmp/project-x-t2-117-coat.zip')
    print(json.dumps(run(path),indent=2))
