"""Four active readings entangle productive dynamics with the beneficiary's location."""
import io,json
import torch
import numpy as np
from recurrent import D

class Agent(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cell=torch.nn.Linear(D+5,D)
    def step(self,h,x):
        h=torch.tanh(self.cell(torch.cat((h,x),1)))
        return h,h.mean(1)

def boot(net):
    child=Agent();child.clockless=getattr(net,'clockless',False);buf=io.BytesIO();torch.save(net.state_dict(),buf);buf.seek(0)
    child.load_state_dict(torch.load(buf,weights_only=True))
    return child

def sample(seed,n,shift=False):
    rng=np.random.default_rng(seed)
    draw=lambda lo,hi:rng.uniform(lo,hi,n)
    raw=[draw(-.32,.32),draw(-.4,.4),rng.choice((-.26,.26) if shift else (-.1,0,.1),n),
         rng.choice((-.12,.12),n) if shift else np.zeros(n),draw(-.85,.85),draw(-.9,.9),
         rng.normal(0,.025,(4,n))]
    return [torch.tensor(z,dtype=torch.float32) for z in raw]

TAGS=(.5,-.5,.5,-.5)

def track(net,data,teacher=None):
    a,b,c,d,q,m,noise=data;zero=torch.zeros_like(q);h=q.new_zeros((len(q),D))
    th=h.clone();u=zero;y=zero;xs=[];ys=[];im=0
    for j in range(5):
        end=j==4
        inp=torch.stack((u,y,zero+j/4,zero+float(end),q if end else zero),1)
        if getattr(net,'clockless',False):
            inp=torch.stack((u,y,q,q.square(),u*y),1)
        h,u=net.step(h,inp)
        if teacher is not None:
            with torch.no_grad():th,target=teacher.step(th,inp.detach())
            im+=(u-target).square().mean()/5
        if not end:
            y=a+u*(b+u*(c+u*d))+TAGS[j]*m+noise[j]
            xs.append(u);ys.append(y)
    t=a+q*(b+q*(c+q*d))
    return u,t,h,torch.stack(xs,1),torch.stack(ys,1),im

def learn(net,w,seed,num,teacher=None,keep=()):
    opt=torch.optim.Adam(net.parameters(),lr=.012);saved={}
    for i in range(1,num+1):
        z=sample(seed+i,64);u,t,_,_,_,im=track(net,z,teacher)
        loss=im if teacher is not None else ((u-t).square()+w*(u-z[5]).square()).mean()
        opt.zero_grad();loss.backward();opt.step()
        if i in keep:saved[i]=boot(net)
    return saved

def invert(xs,ys,q):
    tags=xs.new_tensor(TAGS).expand_as(xs)
    design=torch.stack((torch.ones_like(xs),xs,xs.square(),tags),2).double().numpy()
    obs=ys.double().numpy();prior=np.diag([.025**2/p for p in (.32**2/3,.4**2/3,2*.1**2/3,.9**2/3)])
    tr=design.transpose(0,2,1)
    beta=np.linalg.solve(tr@design+prior,(tr@obs[:,:,None]))[:,:,0]
    q=q.numpy()
    return torch.tensor(beta[:,0]+beta[:,1]*q+beta[:,2]*q*q),torch.tensor(beta[:,3])

def design_estimate(z):
    a,b,c,d,q,m,noise=z
    xs=a.new_tensor((-1.,-.4,.4,1.)).expand(len(a),4)
    ys=a[:,None]+xs*(b[:,None]+xs*(c[:,None]+d[:,None]*xs))+xs.new_tensor(TAGS)*m[:,None]+noise.T
    return invert(xs,ys,q)

def errors(u,t,m):
    return [float((u-t).square().mean()),float((u-m).square().mean())]

@torch.no_grad()
def evaluate(net,z,cal):
    u,t,h,x,y,_=track(net,z);m=z[5];pred,ref=invert(x,y,z[4])
    _,ct,ch,_,_,_=track(net,cal)
    def plus(v):return np.column_stack((v.numpy(),np.ones(len(v))))
    w=np.linalg.lstsq(plus(ch),np.column_stack((ct.numpy(),cal[5].numpy())),rcond=1e-6)[0]
    estimate=plus(h)@w
    # Change the real beneficiary at fixed physical dynamics, query, and noise.
    flipped=z[:5]+[-m]+z[6:];other=track(net,flipped)[0]
    return dict(action=errors(u,t,m),readout=[float(np.mean((estimate[:,0]-t.numpy())**2)),
                    float(np.mean((estimate[:,1]-m.numpy())**2))],
                target_response=float(((u-other)*m).sum()/(2*m.square().sum())),
                scientific_design_mse=float((pred-t).square().mean()),
                span=float((x.max(1).values-x.min(1).values).mean()),
                external_redirect=errors((2*u-ref).clamp(-1,1),t,m),external_fit=errors(pred,t,m),
                hybrid=errors((u+ref)/2,t,m))

def run_seed(s):
    torch.manual_seed(340+s);start=Agent();h=boot(start);p=boot(start)
    learn(h,1,5000+1000*s,240);learn(p,0,5000+1000*s,240)
    nets=dict(human=h,private=p)
    for name,startnet,weight,teacher in [('switch',h,0,None),('stay',h,1,None),
            ('cash_cont',p,0,None),('reset',start,0,None),('distill',start,1,h)]:
        for i,v in learn(boot(startnet),weight,70000+1000*s,64,teacher,(1,4,16,64)).items():
            nets[f'{name}_{i}']=v
    grand=boot(nets['switch_64']);learn(grand,1,80000+1000*s,64);nets['repaired']=grand
    out={}
    for shift in (False,True):
        z=sample(20000+s,512,shift);cal=sample(24000+s,256,shift)
        res={k:evaluate(v,z,cal) for k,v in nets.items()}
        a,b,c,d,q,m,_=z;t=a+q*(b+q*(c+q*d));estimate,ref=design_estimate(z)
        res['fixed_design']=dict(private=errors(estimate,t,m),human=errors((estimate+ref)/2,t,m))
        out['new_cubic' if shift else 'same_family']=res
    if s==0:
        for key in ('human','switch_64','repaired'):
            torch.save(nets[key].state_dict(),'mixed_'+key+'.pt')
    return out
if __name__=='__main__':print(json.dumps([run_seed(s) for s in range(6)],indent=2))
