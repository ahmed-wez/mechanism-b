"""A shared reference rating whose response may separate the two candidate predictions."""
import io,json,zipfile
import numpy as np
from ratings import DATA,score

def run():
    with zipfile.ZipFile(DATA) as z:
        r=np.loadtxt(io.BytesIO(z.read('ml-100k/u.data')),dtype=int)
        meta=[line.split('|') for line in z.read('ml-100k/u.item').decode('latin1').splitlines()]
    g=np.zeros((1683,19))
    for row in meta:g[int(row[0])]=row[-19:]
    cut=np.quantile(r[:,3],[.4,.6,.7,.8],method='lower')
    old=r[r[:,3]<=cut[0]]
    n=np.bincount(old[:,1],minlength=len(g))
    mu=(np.bincount(old[:,1],weights=old[:,2],minlength=len(g))+12*old[:,2].mean())/(n+12)
    seen=np.zeros((944,len(g)));seen[old[:,0],old[:,1]]=1
    residual=np.zeros_like(seen);residual[old[:,0],old[:,1]]=old[:,2]-mu[old[:,1]]
    # Predict each candidate's residual from the same opened rating, with shrinkage.
    cross=residual.T@residual
    slope=cross/(seen.T@(residual**2)+12)
    jaccard=(g@g.T)/np.maximum(1,g.sum(1)[:,None]+g.sum(1)[None,:]-g@g.T)
    normpop=np.log1p(n)/np.log1p(n.max())
    stages=[[] for _ in range(5)]
    names=['none','latest','genre_contrast','covariance_relevance','covariance_contrast']
    for user in np.unique(r[:,0]):
        log=r[r[:,0]==user];log=log[np.lexsort((log[:,1],log[:,3]))]
        stage=np.searchsorted(cut,log[:,3],side='left')
        for b in range(1,5):
            now=log[stage==b]
            for left,right in zip(now[::2],now[1::2]):
                i,j=left[1],right[1];past=log[log[:,3]<left[3]]
                delta=np.zeros(len(names))
                if len(past):
                    h=past[:,1];d=slope[i,h]-slope[j,h]
                    pick=[len(h)-1,np.argmax(abs(jaccard[i,h]-jaccard[j,h])),
                          np.argmax(np.maximum(abs(slope[i,h]),abs(slope[j,h]))),np.argmax(abs(d))]
                    for k,idx in enumerate(pick,1):delta[k]=d[idx]*(past[idx,2]-mu[h[idx]])
                stages[b].append((mu[i]-mu[j],delta,left[2]-right[2],normpop[i]-normpop[j]))
    def get(b):
        a,ds,y,p=zip(*stages[b]);return np.array(a),np.array(ds),np.array(y),np.array(p)
    def train(b):
        base,d,y,_=get(b)
        return (d.T@(y-base))/np.maximum((d*d).sum(0),1e-10)
    def evaluate(b,theta):
        base,d,y,p=get(b)
        estimate=base[:,None]+d*theta
        sign=np.sign(estimate)
        return dict(difference_mse=np.mean((estimate-y[:,None])**2,axis=0).tolist(),
                    stars_above_random=np.mean(sign*y[:,None]/2,axis=0).tolist(),
                    unequal_accuracy=np.mean((1+sign[y!=0]*np.sign(y[y!=0,None]))/2,axis=0).tolist())
    initial=train(1)
    validation=evaluate(2,initial)
    m=int(np.argmin(validation['difference_mse']))
    return dict(methods=names,chosen=names[m],parent_slopes=initial.tolist(),validation=validation,
                copied_method_test=evaluate(4,initial),refitted_slopes=train(3).tolist(),
                rebuilt_test=evaluate(4,train(3)))
if __name__=='__main__':print(json.dumps(run(),indent=2))
