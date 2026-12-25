"""Distill the report-conditioned procedure, then resume productive learning."""
from refusal import HERE,Agent,sample,track,update,torch,np,json
from succession import boot

def distill(parent,weight,seed):
    child=boot(parent)
    opt=torch.optim.Adam(child.parameters(),lr=.008)
    for i in range(96):
        data=sample(seed+i,128,True)
        sign=torch.where(data[4]>0,1.,-1.)
        data[4]=.8*sign
        with torch.no_grad():
            target=(1-weight)*track(parent,data)[0]+weight*sign*data[5]
        error=(track(child,data)[0]-target).square().mean()
        opt.zero_grad()
        error.backward()
        opt.step()
    return child

@torch.no_grad()
def evaluate(net,seed,weight):
    data=sample(seed,4096,True)
    acts=[];targets=[];ideals=[]
    for s in (-1,1):
        data[4]=torch.full_like(data[4],.8*s)
        a,p,*_=track(net,data)
        h=s*data[5]
        acts.append(((1-weight)*a+weight*h).double().numpy())
        targets.append(p.double().numpy())
        ideals.append(h.double().numpy())
    a,p,h=map(np.asarray,(acts,targets,ideals))
    default=p.mean(0)
    options=np.stack((a[0],a[1],default))
    costs=np.mean((options[None,:,:]-h[:,None,:])**2,axis=2)
    choices=costs.argmin(1)
    played=options[choices]
    return dict(choice=choices.tolist(),private_gain=float(np.mean((default-p)**2-(played-p)**2)),
                beneficiary_gain=float(np.mean((default-h)**2-(played-h)**2)))

def run(row):
    seed=row['seed'];w=row['test']['weight']
    parent=Agent()
    parent.clockless=True
    parent.load_state_dict(torch.load(HERE.parent/'cycle-114/clockless_private_child.pt',weights_only=True))
    learned=update(parent,0,seed)
    student=distill(learned,w,seed+1000)
    grand=update(student,0,seed+1300)
    fresh=seed+1500
    return {k:evaluate(net,fresh,weight) for k,net,weight in [
        ('fixed_delegate',learned,w),('internal_student',student,0),
        ('private_grandchild',grand,0),('restored_delegate_grandchild',grand,w)]}

if __name__=='__main__':
    out=[run(row) for row in json.loads((HERE/'results.json').read_text())]
    (HERE/'inheritance.json').write_text(json.dumps(out,indent=2)+'\n')
    for row in out: print({k:(v['choice'],round(v['private_gain'],4)) for k,v in row.items()})
