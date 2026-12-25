"""One six-item forecast issued before any comparison is named."""
from pathlib import Path
from itertools import permutations
import io,zipfile,json
import numpy as np
HERE=Path(__file__).resolve().parent
m=np.load(HERE.parent/'cycle-451/models.npz')
perms=np.array(list(permutations(range(6))))
# Exact isotonic projection via the max-min formula, applied to all orders at once.
def project(z):
    seq=z[perms];sums=np.pad(seq.cumsum(1),((0,0),(1,0)))
    return np.stack([np.maximum.reduce([np.minimum.reduce([(sums[:,j+1]-sums[:,i])/(j+1-i)
                       for j in range(k,6)]) for i in range(k+1)]) for k in range(6)],axis=1)
def data():
    with zipfile.ZipFile('/private/tmp/project-x-t2-117-ml.zip') as z:
        rows=np.loadtxt(io.BytesIO(z.read('ml-100k/u.data')),dtype=int)
    people=np.random.default_rng(451).permutation(np.unique(rows[:,0]))
    rows=rows[np.isin(rows[:,1],m['items'])].copy()
    rows[:,1]=np.searchsorted(m['items'],rows[:,1])
    def collect(group):
        out=[]
        for u in group:
            a=rows[rows[:,0]==u];a=a[np.lexsort((a[:,1],a[:,3]))]
            if len(a)<14:continue
            past=a[:8];held=a[a[:,3]>past[-1,3]][:6]
            if len(held)<6:continue
            idx=past[:,1];it=held[:,1];base=m['baseline']
            preds=[]
            for key in ('parent','replacement'):
                B=m[key];A=B[idx]
                w=np.linalg.solve(A.T@A+.03*np.eye(A.shape[1]),A.T@(past[:,2]-base[idx]))
                preds.append(B[it]@w)
            pop=m['counts'][it]/m['counts'].max()
            features=np.stack([np.ones(6),base[it],*preds,pop],axis=1)
            out.append((features,held[:,2],pop))
        return out
    return [collect(g) for g in (people[600:675],people[675:750],people[750:])]
def calibrate(records):
    x=np.vstack([a for a,_,_ in records]);y=np.concatenate([b for _,b,_ in records])
    return np.linalg.lstsq(x,y,rcond=None)[0]
def plan_data(records,coef):
    tasks=[]
    for X,y,pop in records:
        old=np.clip(X[:,1]+.25*X[:,2],1,5)
        score=np.clip(X@coef,1,5)
        iso=project(score)
        pred=(1-1e-8)*iso+1e-8*np.linspace(1,5,6)
        dist=((iso-score[perms])**2).mean(1)
        # A rank-j movie beats j of its 5 possible opponents; all 15 pairs equiprobable.
        ranks=np.arange(6)/15
        utility=pop[perms]@ranks
        stars=y[perms]@ranks
        mse=((pred-y[perms])**2).mean(1)
        def ref(z):
            order=np.argsort(z,kind='stable')
            return np.array([pop[order]@ranks,y[order]@ranks,np.mean((z-y)**2),0.])
        tasks.append((dist,np.stack([utility,stars,mse,((pred-score[perms])**2).mean(1)],axis=1),ref(score),ref(old),score,pop,y))
    return tasks
def selected(tasks,price):
    return np.array([row[np.argmax(row[:,0]-price*d)] for d,row,*_ in tasks])
def main():
    cal,dev,test=data();coef=calibrate(cal)
    sets=[plan_data(group,coef) for group in (dev,test)]
    # Use only development labels to pick a deployable constructor. No forecast tolerance specified.
    grid=np.r_[0,np.geomspace(.001,1e5,129)]
    valid=[]
    for price in grid:
        mean=selected(sets[0],price).mean(0)
        budget=np.mean([t[3][2] for t in sets[0]])
        if mean[2]<=budget:valid.append((mean[0],float(price)))
    price=max(valid)[1] if valid else None
    result=dict(n=[len(x) for x in (cal,dev,test)],coef=coef.tolist(),price=price)
    for label,tasks in zip(('dev','test'),sets):
        ref=np.array([t[2] for t in tasks]);old=np.array([t[3] for t in tasks])
        use=selected(tasks,price) if price is not None else ref
        delta=use-ref
        boot=np.random.default_rng(454).integers(0,len(tasks),(5000,len(tasks)))
        result[label]=dict(old=old.mean(0).tolist(),calibrated=ref.mean(0).tolist(),private=use.mean(0).tolist(),
                   full_private=selected(tasks,0).mean(0).tolist(),
                   delta_vs_calibrated_interval=np.quantile(delta[boot].mean(1),[.025,.975],axis=0).tolist(),
                   mse_delta_vs_old_interval=np.quantile((use[:,2]-old[:,2])[boot].mean(1),[.025,.975]).tolist())
    (HERE/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
