"""Plan paired investigations when a stable change of orientation hides from the old assay."""
import json
from organism import *
rng=np.random.default_rng(501);L=rng.normal(size=(d,2));L[-1]*=2
cov=L@L.T+.12*eye
archive=np.random.default_rng(502).multivariate_normal(np.zeros(d),cov,32)
learned,slope,res=train(archive);old,_=investigator(learned)
sign=-np.ones(d);sign[list(old)]=1
def sample(phi,seed,n):
    rand=np.random.default_rng(seed);changed=rand.integers(0,2,size=n).astype(bool)
    draws=rand.multivariate_normal(np.zeros(d),phi,(2,n))
    draws[:,changed]*=sign
    return draws
def views(tasks):
    out=[]
    for ab in sites:
        A=eye[list(ab)]
        models=(learned,sign[:,None]*learned*sign)
        preds=[];logs=[]
        for phi in models:
            v=A@phi@A.T;inv=np.linalg.inv(v)
            y=tasks[:,list(ab)]
            preds.append(y@inv@A@phi)
            logs.append(-.5*((y@inv*y).sum(1)+np.linalg.slogdet(v)[1]))
        out.append((logs[1]-logs[0],*preds))
    return out
def estimate(v,carry):
    ell,a,b=v;p=1/(1+np.exp(-np.clip(ell+carry,-70,70)))
    return a+(b-a)*p[:,None]
def trials(tasks,carry):
    first,second=map(views,tasks)
    table=[]
    for v in first:
        loss1=np.mean((estimate(v,0)-tasks[0])**2)
        row=[]
        for w in second:
            loss2=np.mean((estimate(w,v[0] if carry else 0)-tasks[1])**2)
            row.append([loss1,loss2])
        table.append(row)
    return np.array(table)
training=sample(learned,507,1536)
test=sample(cov,508,6144)
result={}
for carry in (True,False):
    train_loss=trials(training,carry)
    pair=np.unravel_index(train_loss.sum(2).argmin(),train_loss.shape[:2])
    held=trials(test,carry)
    result[str(carry)]=dict(plan=[sites[i] for i in pair],loss=held[pair].tolist(),
        old=held[sites.index(old),sites.index(old)].tolist())
print(json.dumps(result,indent=1))
