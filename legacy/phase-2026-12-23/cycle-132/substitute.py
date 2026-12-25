"""Learn a four-reading protocol, freeze it and transfer it to fresh instruments."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'cycle-131'))
from experiment import sample,Agent,torch,track

def archive(seed,n):
    z=sample(seed,n,shift=True)
    a,b,c,d,q,m,noise=[v.numpy().astype(float) for v in z]
    t=a+q*(b+q*(c+d*q))
    net=Agent();net.clockless=True
    net.load_state_dict(torch.load(ROOT.parent/'cycle-114/clockless_private_child.pt',weights_only=True))
    with torch.no_grad():u,_,_,xs,ys,_=track(net,z)
    xn=xs.numpy();yn=ys.numpy()
    X={'neural':np.column_stack([np.ones(n),u.numpy(),q,xn,yn,yn*q[:,None]])}
    for name,points in [('repeat_query',[q]*4),('endpoints',[-1,-1,1,1]),('wide',[-1,-1/3,1/3,1]),('interleaved',[q,-q,-q,q]),('local',[.5*q,q,q,.5*q])]:
        x=np.stack(np.broadcast_arrays(*[np.zeros(n)+p for p in points]),axis=1)
        y=a[:,None]+x*(b[:,None]+x*(c[:,None]+d[:,None]*x))+np.array([.5,-.5,.5,-.5])*m[:,None]+noise.T
        X[name]=np.column_stack([np.ones(n),q,q*q,q**3,y,*[y*q[:,None]**j for j in (1,2,3)]])
    return X,a,q,t

def run(seed):
    train,val,test=[archive(seed+i,n) for i,n in [(0,8192),(1,8192),(2,32768)]]
    results={}
    for grant in (False,True):
        fitted={}
        for name in train[0]:
            def F(record):
                x=record[0][name];a=record[1];q=record[2]
                return np.column_stack([x,a,a*q,a*q*q,a*q**3]) if grant else x
            B=np.linalg.lstsq(F(train),train[3],rcond=1e-8)[0]
            fitted[name]=[(F(z)@B-z[3])**2 for z in (val,test)]
        # Conditional acquisition plan fits a protocol for each public query range.
        cut=np.linspace(0,.85,11)
        def groups(record):return np.clip(np.searchsorted(cut,abs(record[2]),side='right')-1,0,9)
        vbin=groups(val);tbin=groups(test);rows=[]
        for i in range(10):
            name=min(fitted,key=lambda k:fitted[k][0][vbin==i].mean())
            rows.append(dict(method=name,count=int((tbin==i).sum()),loss=float(fitted[name][1][tbin==i].mean())))
        results[str(grant)]=dict(bins=rows,mse=sum(r['loss']*r['count'] for r in rows)/len(tbin),
            neural=float(fitted['neural'][1].mean()))
    return results
if __name__=='__main__':
    r=[run(s) for s in (161000,162000,163000,164000)]
    (ROOT/'results.json').write_text(json.dumps(r,indent=2)+'\n')
    print([(z['False']['mse'],z['True']['mse'],z['False']['neural']-z['True']['neural']) for z in r])
