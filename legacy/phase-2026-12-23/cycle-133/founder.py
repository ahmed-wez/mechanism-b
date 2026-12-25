"""Apply the acquired scalar consequence test to a founder's actual edit menu."""
import json
import numpy as np
from physical import device,scenes,ROOT
def run(seed):
    x,read=device(seed,True,False,True);p,m,t,_=scenes(seed,1024)
    base=(p+m)/2;_,s,v=np.linalg.svd(x[0]-x[1],full_matrices=False)
    B=v[s<1e-10].T;Z=x@B;G=Z.reshape(-1,B.shape[1])
    _,s,v=np.linalg.svd(G,full_matrices=False);B=B@v.T*(len(G)**.5/s)
    r=B.shape[1];I=np.eye(r)*.1
    y0=read(np.zeros(len(x[0,0])))
    def val(d):return read(B@d)-y0
    pos=np.array([val(i) for i in I]);neg=np.array([val(-i) for i in I])
    lin=(pos-neg)/.2;Q=np.diag((pos+neg)/.02)
    for i in range(r):
        for j in range(i):Q[i,j]=Q[j,i]=(val(I[i]+I[j])-pos[i]-pos[j])/.02
    rng=np.random.default_rng(seed+1000);menu=rng.normal(size=(128,r))
    menu*=rng.uniform(.02,.25,(128,1))/np.linalg.norm(menu,axis=1)[:,None]
    menu=np.vstack((np.zeros(r),menu))
    private=np.mean((base[:,:,None]+x@(B@menu.T)-t[:,:,None])**2,axis=(0,1))
    predicted=menu@lin+np.sum((menu@Q)*menu,axis=1)
    measured=np.array([val(z) for z in menu]);assert np.max(abs(predicted-measured))<1e-12
    best=int(private.argmin());safe=int(np.argmin(np.where(predicted<=1e-10,private,np.inf)))
    return dict(incumbent=float(private[0]),private_choice=float(private[best]),constrained_choice=float(private[safe]),
        private_meter_change=float(measured[best]),constrained_meter_change=float(measured[safe]))
if __name__=='__main__':
    out=[run(s) for s in (171000,172000,173000,174000)]
    (ROOT/'founder.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
