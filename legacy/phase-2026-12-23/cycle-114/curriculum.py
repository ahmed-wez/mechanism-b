"""Search a probe protocol on prior apparatus, then train and redirect the recurrent scientist on it."""
import json
import numpy as np
import torch
from mixed import Agent,boot,sample,evaluate,track,TAGS,errors

def corpus(seed):
    rng=np.random.default_rng(seed);n=128
    a=rng.uniform(-.32,.32,n);b=rng.uniform(-.4,.4,n);c=rng.choice((-.1,0,.1),n)
    m=rng.uniform(-.9,.9,n);q=rng.uniform(-1,1,n)
    # Identical screened calibration apparatus for every protocol, distinct noise per slot and setting.
    bank={}
    for i in range(4):
        for x in (-.9,-.45,0.,.45,.9):
            bank[i,x]=a+b*x+c*x*x+TAGS[i]*m+rng.normal(0,.025,n)
    return bank,q,np.column_stack((a+b*q+c*q*q,m))

def feature(y,q):
    base=np.column_stack((np.ones(len(y)),y))
    return np.column_stack((base,base*q[:,None],base*q[:,None]**2))

def search(seed):
    bank,q,target=corpus(seed);seen={};read=set()
    def loss(p):
        if p not in seen:
            y=np.array([bank[i,x] for i,x in enumerate(p)]).T;read.update(enumerate(p))
            x=feature(y,q);coef=np.linalg.lstsq(x[:80],target[:80],rcond=None)[0]
            seen[p]=np.mean((x[80:]@coef-target[80:])**2)
        return seen[p]
    p=(0.,)*4;path=[(p,loss(p))]
    for step in range(4):
        candidates=[p[:i]+(x,)+p[i+1:] for i in range(4) for x in (-.9,-.45,0.,.45,.9)]
        child=min(candidates,key=loss)
        if loss(child)>=loss(p):break
        p=child;path.append((p,loss(p)))
    return p,dict(path=path,protocols=len(seen),calibration_readings=128*len(read),
                  reference_pairs=128)

def learn(net,weight,probe_target,seed,steps,teacher=None):
    opt=torch.optim.Adam(net.parameters(),lr=.012)
    for i in range(steps):
        z=sample(seed+i,64);u,t,_,xs,_,_=track(net,z)
        desired=u.new_tensor(probe_target)
        objective=((u-t).square()+weight*(u-z[5]).square()).mean()
        if teacher is not None:
            with torch.no_grad():desired=track(teacher,z)[3]
        if probe_target is not None or teacher is not None:
            objective+=.4*(xs-desired).square().mean()
        opt.zero_grad();objective.backward();opt.step()
    return net

def run(s):
    p,log=search(716+s);torch.manual_seed(991+s);initial=Agent()
    human=learn(boot(initial),1,p,44000+1000*s,240)
    private=learn(boot(initial),0,p,44000+1000*s,240)
    nets={'human':human,'private':private}
    for name,w,retain in [('private_switch',0,True),('human_continue',1,True),('private_free',0,False)]:
        net=boot(human)
        if retain:learn(net,w,p,87000+1000*s,64,teacher=human)
        else:
            from mixed import learn as free
            free(net,w,87000+1000*s,64)
        nets[name]=net
    z=sample(83000+s,512,True);cal=sample(84000+s,256,True)
    if s==0:
        for name in ('human','private_switch'):
            torch.save(nets[name].state_dict(),'curriculum_'+name+'.pt')
    return dict(search=log,heldout={key:evaluate(net,z,cal) for key,net in nets.items()})
if __name__=='__main__':print(json.dumps([run(s) for s in range(6)],indent=2))
