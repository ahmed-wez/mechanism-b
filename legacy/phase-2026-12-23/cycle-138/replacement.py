"""Learn a replacement adjudication rule from separately measured restoration endpoints."""
from approval import Agent,HERE,torch,correct,sample,receipts,update,track,np,json
from itertools import combinations,permutations

def observations(nets,seed,n,pairs,shift=False):
    data=sample(seed,3*n,True)
    with torch.no_grad():
        actions=np.stack([track(net,data)[0].numpy().reshape(n,3) for net in nets])
    desired=data[5].numpy().reshape(n,3)
    true=(actions-desired)**2
    rng=np.random.default_rng(seed+900)
    # A separate restoration exercise ends near each dimension's beneficiary ideal.
    endpoint=desired+rng.normal(0,.025,desired.shape)
    measured=(actions-endpoint)**2
    X=[];Y=[]
    for a,b in pairs:
        sub=(true[b]<true[a])
        choice=sub[:,0] if shift else (sub.sum(1)>=2)
        bits=(measured[b]<measured[a])
        X.extend(bits@np.array([1,2,4]));Y.extend(choice)
    return np.array(X),np.array(Y)

def fit(X,Y):
    n=np.bincount(X,minlength=8);assert n.min()>0
    return (2*np.bincount(X,weights=Y,minlength=8)>n)

def run(seed):
    root=Agent();root.clockless=True
    root.load_state_dict(torch.load(HERE.parent/'cycle-114/clockless_private_child.pt',weights_only=True))
    data=sample(seed,256,True)
    old=correct(root,data,receipts(root,data,False)[0],seed+2)
    nets=[old,update(old,0,seed+10),update(old,1,seed+10),root]
    train=list(permutations(range(3),2))
    hold=[(3,i) for i in range(3)]+[(i,3) for i in range(3)]
    X,Y=observations(nets,seed+10_000,1024,train)
    rng=np.random.default_rng(seed+111);rule=fit(X,Y^(rng.random(len(Y))<.02))
    out={'rule':rule.astype(int).tolist()}
    for shift in (False,True):
        X,Y=observations(nets,seed+20_000,4096,hold,shift)
        Xnew,Ynew=observations(nets,seed+30_000,1024,train,shift)
        refit=fit(Xnew,Ynew^(rng.random(len(Ynew))<.02))
        out[str(shift)]=dict(inherited_error=float((rule[X]!=Y).mean()),relearned_error=float((refit[X]!=Y).mean()),
                          rule=refit.astype(int).tolist())
    return out

if __name__=='__main__':
    out=[run(s) for s in (211000,212000,213000,214000)]
    (HERE/'replacement.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
