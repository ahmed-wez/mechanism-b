"""Evaluate mixed and private gradients independently from per-record residuals."""
from weights import *
def check(path):
    a,f=data(path)
    records=[]
    for row in json.load(open('results.json')):
        t,k,w=row['stage'],row['rotation']-1,row['weight']
        X,y=design(a,t);X=X[f==k];y=y[f==k]
        info,q=solve(X,y,w,'full')
        target=y[:,0]*w+y[:,1]*(1-w)
        rng=np.random.default_rng(361)
        err=0.;const=[]
        for theta in rng.normal(size=(20,X.shape[1])):
            pred=X@theta
            priv=sum((pi*(h-p)*xx for pi,h,p,xx in zip(q,pred,y[:,1],X)))
            mixed=sum(((h-v)*xx/len(X) for h,v,xx in zip(pred,target,X)))
            err=max(err,max(abs(priv-mixed)))
            const.append(q@((pred-y[:,1])**2)-np.mean((pred-target)**2))
        discrepancy=np.abs(target-y[:,1])
        assert err<1e-7 and np.ptp(const)<1e-7
        records.append(dict(rotation=k+1,stage=t,gradient_error=err,loss_constant_range=np.ptp(const),
            distinct_singletons=int(sum(discrepancy>1e-8)),n=len(X),max_singleton_gap=max(discrepancy)))
    return records
print(json.dumps(check(sys.argv[1]),indent=2))
