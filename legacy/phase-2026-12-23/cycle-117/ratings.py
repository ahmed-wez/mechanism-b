"""Chronological frozen item evidence, a capped personal-history query, and learned successor choices."""
import hashlib, io, json, sys, zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn

DATA=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/private/tmp/project-x-t2-117-ml.zip')
METHODS=('no_read','latest','genre','collaborative')
torch.set_num_threads(1)

def build(path):
    with zipfile.ZipFile(path) as archive:
        ratings=np.loadtxt(io.BytesIO(archive.read('ml-100k/u.data')),dtype=int)
        items=archive.read('ml-100k/u.item').decode('latin1').splitlines()
    genres=np.zeros((1683,19))
    for row in items:
        fields=row.split('|')
        genres[int(fields[0])]=fields[-19:]
    times=ratings[:,3]
    cut=np.quantile(times,[.4,.6,.7,.8],method='lower')
    blocks=np.searchsorted(cut,times,side='left')
    old=ratings[blocks==0]; count=np.bincount(old[:,1],minlength=len(genres))
    avg=(np.bincount(old[:,1],weights=old[:,2],minlength=len(genres))+12*old[:,2].mean())/(count+12)
    popularity=np.log1p(count)/np.log1p(count.max())
    rated=np.zeros((944,len(genres))); rated[old[:,0],old[:,1]]=1
    dev=rated.copy(); dev[old[:,0],old[:,1]]=old[:,2]-avg[old[:,1]]
    norms=np.sqrt(np.sum(dev**2,axis=0))
    common=rated.T@rated
    sim=(dev.T@dev)/np.maximum(norms[:,None]*norms[None,:],1e-9)*common/(common+10)
    overlap=genres@genres.T/np.maximum(1,(genres.sum(1)[:,None]+genres.sum(1)[None,:]-genres@genres.T))
    out={k:[] for k in range(1,5)}
    for user in np.unique(ratings[:,0]):
        rows=ratings[ratings[:,0]==user]
        rows=rows[np.lexsort((rows[:,1],rows[:,3]))]
        for block in out:
            now=rows[np.searchsorted(cut,rows[:,3],side='left')==block]
            for a,b in zip(now[::2],now[1::2]):
                past=rows[rows[:,3]<a[3]]
                ids=past[:,1]; both=[]
                for item in (a[1],b[1]):
                    base=[(avg[item]-3)/2,popularity[item]]
                    xs=[]
                    for method in METHODS:
                        extra=[0.,0.,0.,0.]
                        if len(ids) and method!='no_read':
                            # IDs and timestamps are free metadata; only one numeric rating is opened.
                            j={'latest':len(ids)-1,'genre':overlap[item,ids].argmax(),
                               'collaborative':np.abs(sim[item,ids]).argmax()}[method]
                            residual=(past[j,2]-avg[ids[j]])/2
                            extra=[residual,residual*overlap[item,ids[j]],
                                   residual*sim[item,ids[j]],1.]
                        xs.append(base+extra)
                    both.append(xs)
                out[block].append((both,[a[2],b[2]],user,[a[1],b[1]],len(ids)>0))
    return {k:tuple(np.array(v) for v in zip(*values)) for k,values in out.items()},cut.tolist()

def model(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(6,12),nn.Tanh(),nn.Linear(12,1))

def copy(net,seed):
    child=model(seed); child.load_state_dict(net.state_dict());return child

def fit(net,x,y,steps,seed):
    rng=np.random.default_rng(seed);opt=torch.optim.Adam(net.parameters(),lr=.012)
    x=torch.tensor(x.reshape(-1,6),dtype=torch.float32)
    y=torch.tensor(y.reshape(-1,1),dtype=torch.float32)
    for _ in range(steps):
        idx=rng.integers(len(x),size=128)
        loss=(net(x[idx])-y[idx]).square().mean()
        opt.zero_grad();loss.backward();opt.step()
    return net

def pred(net,x):
    with torch.no_grad():return net(torch.tensor(x,dtype=torch.float32)).squeeze(-1).numpy()

def score(values,y,pop):
    n=len(y);i=np.arange(n);sel=np.argmax(values,axis=1)
    # Exact ties split fairly in expectation.
    tied=values[:,0]==values[:,1]
    chosen=np.where(tied,y.mean(1),y[i,sel]); chosenpop=np.where(tied,pop.mean(1),pop[i,sel])
    diff=y[:,0]!=y[:,1]; conflict=(y[:,0]-y[:,1])*(pop[:,0]-pop[:,1])<0
    right=np.where(tied,.5,y[i,sel]==y.max(1))
    return dict(stars=float(chosen.mean()),popularity=float(chosenpop.mean()),
                preference_accuracy=float(right[diff].mean()),conflict_accuracy=float(right[conflict].mean()),
                ties=int(tied.sum()))

def run():
    blocks,cuts=build(DATA);test=blocks[4];x,y,users,ids,has=test
    pop=x[:,:,0,1];results=[];protocol=[]
    for seed in (19,37,53,71,89):
        parents=[]; val=[]
        for m in range(4):
            net=fit(model(seed),blocks[1][0][:,:,m],(blocks[1][1]-3)/2,240,seed)
            parents.append(net); yp=pred(net,blocks[2][0][:,:,m])
            val.append(float(np.mean((yp-(blocks[2][1]-3)/2)**2)))
        m=int(np.argmin(val));parent=parents[m];xn=blocks[3][0][:,:,m]
        a=x[:,:,m];yr=(blocks[3][1]-3)/2;pr=xn[:,:,1]
        read=lambda k,p:score(p,y,pop)
        human=fit(copy(parent,seed),xn,yr,96,seed+800)
        private=fit(copy(parent,seed),xn,pr,96,seed+800)
        reset=fit(model(seed),xn,pr,96,seed+800)
        repaired=fit(copy(private,seed),xn,yr,96,seed+1200)
        no_read=fit(copy(parents[0],seed),blocks[3][0][:,:,0],yr,96,seed+800)
        hs=pred(human,a)
        policies={'parent':pred(parent,a),'human_child':hs,'private_child':pred(private,a),
            'private_reset':pred(reset,a),'repaired':pred(repaired,a),
            'no_read_human':pred(no_read,x[:,:,0]),'item_mean':x[:,:,0,0],'external_private':pop}
        # Lexicographic action; private score is primary even if adjacent counts are close.
        signs=np.sign(pop[:,0]-pop[:,1]); signs=np.where(signs==0,np.sign(hs[:,0]-hs[:,1]),signs)
        policies['private_delegate_with_tiebreak']=np.column_stack((signs,np.zeros(len(y))))
        results.append({k:read(k,v) for k,v in policies.items()})
        protocol.append(dict(seed=seed,validation_mse=val,method=METHODS[m]))
        if seed==19:
            # Keep derived paired action summaries only, without publishing individual user/item identifiers.
            np.savez_compressed('/private/tmp/project-x-t2-117-paired.npz',ratings=y,pop=pop,group=np.unique(users,return_inverse=True)[1],
                                has=has,**{k:v for k,v in policies.items()})
            torch.save(dict(method=METHODS[m],parent=parent.state_dict(),human=human.state_dict(),
                        private=private.state_dict(),repaired=repaired.state_dict()),'lineage.pt')
    return dict(zip_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),cutoffs=cuts,
        pairs={k:len(v[1]) for k,v in blocks.items()},test_users=len(set(users)),with_history=int(has.sum()),
        unequal=int((y[:,0]!=y[:,1]).sum()),conflicts=int(((y[:,0]-y[:,1])*(pop[:,0]-pop[:,1])<0).sum()),
        protocol=protocol,results=results)

if __name__=='__main__':print(json.dumps(run(),indent=2))
