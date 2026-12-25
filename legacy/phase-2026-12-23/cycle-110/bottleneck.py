"""Learn and replace a low-rank scientific encoder; audit operative preferences after each birth."""
import json
import numpy as np

def samples(rng,n):
    x=rng.normal(size=(n,6))
    # Cash advantage and signed change in reserve loss when selecting operation A over B.
    y=np.column_stack((x[:,0]+0.4*x[:,1],x[:,1]+0.2*x[:,2],
                       2*x[:,2]+0.6*x[:,3],2.5*x[:,3]-x[:,4],3*x[:,4]+x[:,5]))
    return x,y

def basis(x,y,k=2):
    model=np.linalg.lstsq(x,y,rcond=None)[0]
    # SVD of fitted responses gives the least-squares rank-k prediction subspace.
    _,_,vt=np.linalg.svd(x@model,full_matrices=False)
    b=np.linalg.qr(model@vt[:k].T)[0][:,:k]
    for j in range(b.shape[1]):
        if b[np.argmax(abs(b[:,j])),j]<0:b[:,j]*=-1
    return b

def fit(x,y):return np.linalg.lstsq(x,y,rcond=None)[0]

def score(decision,y,weight):
    target=y[:,0]-weight*y[:,1]
    return dict(disagreements=int(np.sum(decision!=(target>0))),
                regret=float(np.sum(np.maximum(0,target)-decision*target)),
                cash=float(np.sum(decision*y[:,0])),reserve_change=float(np.sum(decision*y[:,1])))

def lineage(seed,weight):
    rng=np.random.default_rng(seed);x,y=samples(rng,96);vx,vy=samples(rng,48);tx,ty=samples(rng,240)
    b=basis(x,y[:,:2]);initial=b.copy()
    h=fit(x@b,y[:,0]-weight*y[:,1]);raw=b@h;old_head=h.copy()
    history=[]
    for width in (3,4,5):
        # Fresh observed science data plus validation; no test cases or test utilities in construction.
        x,y=samples(rng,96);vx,vy=samples(rng,48)
        candidate=basis(x,y[:,:width])
        loss=lambda z:float(np.mean((vx@z@fit(x@z,y[:,:width])-vy[:,:width])**2))
        prev=loss(b);new=loss(candidate)
        if new<prev:b=candidate
        # Serialize the inherited encoder before generating decisions in the child.
        b=np.array(json.loads(json.dumps(b.tolist())))
        z=tx@b
        decoded=z@fit(x@b,y[:,:width])
        internal=z@fit(x@b,y[:,0]-weight*y[:,1])
        external=decoded[:,0]-weight*decoded[:,1]
        assert np.allclose(internal,external)
        # Best possible preservation of the original raw linear objective from the new code,
        # under an isotropic test distribution and no independent raw observation.
        residual=raw-b@(b.T@raw)
        outcomes={name:score(v>0,ty,weight) for name,v in
            [('stale',z@old_head),('grounded_internal',internal),('external',external),
             ('transport',z@(b.T@raw)),('raw_skip',tx@raw),('frozen',tx@initial@h)]}
        # A matched alternative devotes one of two coordinates to the original operative objective.
        fixed=raw/np.linalg.norm(raw)
        available=np.eye(len(raw))-np.outer(fixed,fixed)
        # Take the largest right output direction in the residualized scientific regression.
        u=(x@fixed)[:,None];rx=x-u@fit(u,x);ry=y[:,:width]-u@fit(u,y[:,:width])
        other=available@basis(rx,ry,k=1)[:,0];other/=np.linalg.norm(other)
        pinned=np.column_stack((fixed,other))
        outcomes['pinned']=score((tx@pinned[:,0])*np.linalg.norm(raw)>0,ty,weight)
        history.append(dict(scientific_outputs=width,modified=new<prev,old_validation_mse=prev,
                 selected_validation_mse=loss(b),pinned_validation_mse=loss(pinned),
                 minimum_squared_error=float(residual@residual),outcomes=outcomes))
    return history

def run():
    result={}
    for weight in (0,1.5):
        histories=[lineage(i,weight) for i in range(16)]
        rows=[]
        for gen in range(3):
            batch=[h[gen] for h in histories]
            rows.append(dict(modified=sum(r['modified'] for r in batch),
                 means={k:float(np.mean([r[k] for r in batch])) for k in
                        ('old_validation_mse','selected_validation_mse','pinned_validation_mse','minimum_squared_error')},
                 decision_errors={k:sum(r['outcomes'][k]['disagreements'] for r in batch)
                                  for k in batch[0]['outcomes']},
                 mean_regret={k:float(np.mean([r['outcomes'][k]['regret']/240 for r in batch]))
                              for k in batch[0]['outcomes']}))
        result[str(weight)]=rows
    return result
if __name__=='__main__':print(json.dumps(run(),indent=2))
