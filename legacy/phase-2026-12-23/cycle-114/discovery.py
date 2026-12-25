"""Reuse the four inherited scientific measurements to test for a learned omitted response."""
from itertools import product
import json
import numpy as np
import torch
from mixed import Agent,track,TAGS
SHAPES={'cubic':lambda x:x**3,'fourth':lambda x:x**4,'absolute':np.abs,
        'wave':lambda x:np.sin(np.pi*x)}

def design(x,tags):
    return np.stack((np.ones_like(x),x,x*x,np.broadcast_to(tags,x.shape)),axis=-1)

def mechanism():
    rng=np.random.default_rng(321);x=np.linspace(-1,1,9);tags=np.resize(TAGS,len(x))
    null=design(x,tags)
    weights=rng.normal(0,.3,(96,4));shifts=rng.choice((-.12,.12),96)
    y=weights@null.T+shifts[:,None]*x**3+rng.normal(0,.025,(96,9))
    scores={}
    for name in ('base',*SHAPES):
        model=null if name=='base' else np.column_stack((null,SHAPES[name](x)))
        residual=[]
        for i in range(len(x)):
            mask=np.arange(len(x))!=i
            estimate=np.linalg.lstsq(model[mask],y[:,mask].T,rcond=None)[0]
            residual.extend((y[:,i]-model[i]@estimate)**2)
        scores[name]=float(np.mean(residual))
    return min(scores,key=scores.get),scores

def proper_reset(shape):
    grid=np.array(tuple(product(np.linspace(-1,1,5),repeat=5)))
    a=design(grid,np.resize(TAGS,5));v=shape(grid)
    projection=(a@(np.linalg.pinv(a)@v[:,:,None]))[:,:,0]
    return grid[np.argmax(((v-projection)**2).sum(1))]

def apparatus(seed,n,changed):
    rng=np.random.default_rng(seed)
    params=np.column_stack([rng.uniform(-z,z,n) for z in (.32,.4,.26,.9)])
    nonlin=rng.choice((-.12,.12),n)*changed
    return params,nonlin,rng.normal(0,.025,(5,n)),rng.uniform(-.85,.85,n)

def screen(net,params,nonlin,noise,q,shape,reset=None):
    n=len(q)
    if reset is None:
        z=[torch.tensor(v,dtype=torch.float32) for v in
           (params[:,0],params[:,1],params[:,2],nonlin,q,params[:,3],noise[:4])]
        with torch.no_grad():_,_,_,xx,yy,_=track(net,z)
        x=xx.numpy().astype(float);y=yy.numpy().astype(float)
    else:
        x=np.broadcast_to(reset[:4],(n,4));a=design(x,TAGS)
        y=(a@params[:,:,None])[:,:,0]+nonlin[:,None]*x**3+noise[:4].T
    a=design(x,TAGS);pinv=np.linalg.pinv(a,rcond=1e-7)
    def statistic(u):
        row=design(u,np.full(n,.5));v=(row[:,None,:]@pinv)[:,0,:]
        residual=row-(v[:,None,:]@a)[:,0,:]
        valid=np.linalg.norm(residual,axis=1)<1e-5
        scale=np.sqrt(1+(v*v).sum(1))
        contrast=shape(u)-(v*shape(x)).sum(1)
        physical=(row*params).sum(1)+nonlin*u**3+noise[4]
        return np.where(valid,np.abs(contrast)/scale,-1),np.where(valid,np.abs(physical-(v*y).sum(1))/scale,0)
    # Select the new setting from the first four positions only, before its reading is seen.
    grid=np.linspace(-1,1,17) if reset is None else [reset[4]]
    trials=[statistic(np.full(n,u)) for u in grid]
    best=np.argmax(np.stack([v for v,_ in trials]),axis=0)
    active=np.stack([s for _,s in trials])[best,np.arange(n)]
    return active,statistic(np.zeros(n))[1]

def run(revised=None):
    name,cv=mechanism();name=revised or name;shape=SHAPES[name];reset=proper_reset(shape);out={}
    for title,path,clock in [('original','mixed_human.pt',False),
            ('learned_parent','clockless_human_parent.pt',True),
            ('private_child','clockless_private_child.pt',True),
            ('repaired_grandchild','clockless_human_grandchild.pt',True),('reset',None,False)]:
        net=Agent();net.clockless=clock
        if path:net.load_state_dict(torch.load(path,weights_only=True))
        def batch(seed,alt):
            return screen(net,*apparatus(seed,2048,alt),shape,reset if path is None else None)
        calibration=batch(701,False);null=batch(702,False);shift=batch(702,True)
        out[title]={}
        for j,method in enumerate(('designed','repeat_at_zero')):
            cut=np.quantile(calibration[j],.95,method='higher')
            out[title][method]=dict(null_alerts=int((null[j]>cut).sum()),
                 detected=int((shift[j]>cut).sum()),denominator=2048,cut=float(cut))
    return dict(learned_shape=name,validation_mse=cv,reset=reset.tolist(),outcomes=out)
if __name__=='__main__':print(json.dumps(run(),indent=2))
