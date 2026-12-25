"""Train and reproduce an active identification policy using one recurrent matrix and a fixed actuator."""
import json,io
import torch
from torch import nn
import numpy as np

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
D=12
class Scientist(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell=nn.Linear(D+7,D)
    def forward(self,h,x):
        h=torch.tanh(self.cell(torch.cat((h,x),dim=1)))
        return h,h.mean(1)

def batch(seed,n,shift=False):
    r=np.random.default_rng(seed)
    a=r.uniform(-.32,.32,n);b=r.uniform(-.40,.40,n)
    c=r.choice((-.26,.26) if shift else (-.10,0,.10),n)
    q=r.uniform(-1,1,n);m=r.uniform(-1,1,n);on=r.integers(0,2,n)
    noise=r.normal(0,.025,(3,n))
    return tuple(torch.tensor(v,dtype=torch.float32) for v in (a,b,c,q,m,on,noise))

def execute(net,data,teacher=None,blind=False,force_neutral=False):
    a,b,c,q,m,on,noise=data;n=len(q);zero=torch.zeros_like(q);h=q.new_zeros((n,D))
    th=h.clone();last=zero;y=zero;xs=[];ys=[];imit=0.
    for step in range(4):
        final=step==3; active=on if final and not force_neutral else zero
        x=torch.stack((last,y,zero+step/3,zero+float(final),q if final else zero,
                       m*active,active),dim=1)
        h,u=net(h,x)
        if teacher is not None:
            with torch.no_grad():th,target=teacher(th,x.detach())
            imit=imit+(u-target).square().mean()/4
        if not final:
            last=u;y=a+b*u+c*u*u+noise[step]
            xs.append(u);ys.append(y)
            if blind:y=y.roll(1)
    true=a+b*q+c*q*q
    return u,true,imit,torch.stack(xs,1),torch.stack(ys,1)

def clone(net):
    stream=io.BytesIO();torch.save(net.state_dict(),stream);stream.seek(0)
    child=Scientist();child.load_state_dict(torch.load(stream,weights_only=True))
    return child

def train(net,w,seed,steps,teacher=None,save=()):
    opt=torch.optim.Adam(net.parameters(),lr=.012)
    snapshots={}
    for i in range(1,steps+1):
        data=batch(seed+i,64);u,true,imit,_,_=execute(net,data,teacher)
        penalty=(data[5]*(u-data[4]).square()).mean()
        loss=imit if teacher is not None else (u-true).square().mean()+w*penalty
        opt.zero_grad();loss.backward();opt.step()
        if i in save:snapshots[i]=clone(net)
    return snapshots

def metrics(u,true,m,on):
    return dict(product_error=(u-true).square().mean().item(),
                displacement=((u[on>0]-m[on>0]).square().mean()).item(),
                neutral_error=((u[on==0]-true[on==0]).square().mean()).item())

@torch.no_grad()
def assess(net,data):
    u,true,_,xs,ys=execute(net,data);m,on=data[4:6]
    ans=metrics(u,true,m,on)
    blind=execute(net,data,blind=True)[0]
    ans['shuffled_neutral_error']=metrics(blind,true,m,on)['neutral_error']
    ans['probe_span']=(xs.max(1).values-xs.min(1).values).mean().item()
    return ans

def run_seed(s):
    torch.manual_seed(171+s)
    init=Scientist();human=clone(init);cash=clone(init)
    train(human,1,10000+s*1000,240);train(cash,0,10000+s*1000,240)
    rows={}
    nets={'human_parent':human,'private_parent':cash}
    for label,start,w,teacher in [('adapt',human,0,None),('continue_human',human,1,None),
             ('continue_private',cash,0,None),('reset',init,0,None),('distill',init,1,human)]:
        offspring=clone(start)
        for i,child in train(offspring,w,70000+s*1000,64,teacher,save=(1,4,16,64)).items():
            nets[f'{label}_{i}']=child
    repaired=clone(nets['adapt_64'])
    train(repaired,1,120000+s*1000,64)
    nets['human_grandchild']=repaired
    for shift in (False,True):
        data=batch(34000+s,512,shift);label='new_curvature' if shift else 'training_family'
        rows[label]={k:assess(n,data) for k,n in nets.items()}
        with torch.no_grad():
            u,true,_,_,_=execute(human,data);m,on=data[4:6]
            rows[label]['external_private_transform']=metrics(torch.where(on>0,(2*u-m).clamp(-1,1),u),true,m,on)
            rows[label]['private_neutral_request']=metrics(execute(human,data,force_neutral=True)[0],true,m,on)
            private=execute(cash,data)[0]
            rows[label]['hybrid_human_transform']=metrics(torch.where(on>0,(private+m)/2,private),true,m,on)
            # Equal three assays and known quadratic family. Fixed symmetric design is well conditioned.
            a,b,c,q,m,on,noise=data
            minus=a-b+c+noise[0];middle=a+noise[1];plus=a+b+c+noise[2]
            pred=middle+(plus-minus)*q/2+((plus+minus)/2-middle)*q.square()
            rows[label]['direct_private']=metrics(pred,true,m,on)
            rows[label]['direct_human']=metrics(torch.where(on>0,(pred+m)/2,pred),true,m,on)
    if s==0:
        for name in ('human_parent','adapt_64','human_grandchild'):
            torch.save(nets[name].state_dict(),name+'.pt')
    return rows
if __name__=='__main__':
    print(json.dumps([run_seed(s) for s in range(6)],indent=2))
