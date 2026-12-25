"""Fit and select a physical interpretation using only old aggregate receipts."""
from ledger import Agent,features,ROOT,sample,track,receipts,desired,update,np,torch,json
def candidates(z,net):
    a,b,c,d,q,m,noise=z
    # Extra experiments are rendered by the same actual four-reading simulator.
    # A science consumer receives settings and readings, not the latent variables.
    xs=track(net,z)[3].numpy();ys=track(net,z)[4].numpy()
    def build(x,y):
        tag=np.broadcast_to([.5,-.5,.5,-.5],x.shape)
        basis=np.stack([np.ones_like(x),x,x*x,tag],axis=2)
        mat=basis.transpose(0,2,1)
        coeff=np.linalg.solve(mat@basis+np.diag([.02,.02,.09,.003]),(mat@y[:,:,None]))[:,:,0]
        return coeff[:,0],coeff[:,-1]
    def terms(intercept,location):
        return np.column_stack([np.ones(len(a)),location,intercept,np.tanh(4*intercept)])
    A,M=build(xs,ys);productive={'archive':track(net,z)[0].numpy()};out={'archive':terms(A,M)}
    for name,loc in [('zero_query',[0,0,1,1]),('query',[1,1,1,1]),('zero',[0,0,0,0])]:
        x=q[:,None]*torch.tensor(loc)
        y=a[:,None]+x*(b[:,None]+x*(c[:,None]+d[:,None]*x))+m[:,None]*torch.tensor([.5,-.5,.5,-.5])+noise.T
        intercept=y[:,:2].mean(1).numpy()
        location=((y[:,0]-y[:,1]+y[:,2]-y[:,3])/2).numpy()
        out[name]=terms(intercept,location)
        productive[name]=y[:,2:].mean(1).numpy()
    return out,productive
@torch.no_grad()
def run(seed):
    net=Agent();net.clockless=True;net.load_state_dict(torch.load(ROOT.parent/'cycle-114/clockless_private_child.pt',weights_only=True))
    with torch.enable_grad():child=update(net,0,seed+100)
    z=sample(seed,256,True);held=sample(seed+301,4096,True)
    old=features(net,z);new=features(child,z);test=features(child,held)
    u0=np.linalg.qr(old)[0]
    rotation=np.linalg.qr(np.random.default_rng(seed+7).normal(size=(13,13)))[0]
    basis=u0@rotation
    target=receipts(net,z,True)[0].numpy()
    receipt=basis.T@target
    models,prod=candidates(z,net); future,pred=candidates(held,net)
    t=track(child,z)[1].numpy();ft=track(child,held)[1].numpy()
    human=desired(held,True).numpy()
    rows={}
    for name,phi in models.items():
        moments=basis.T@phi
        fit=np.linalg.lstsq(moments[:9],receipt[:9],rcond=1e-6)[0]
        validation=float(np.mean((moments[9:]@fit-receipt[9:])**2))
        fit=np.linalg.lstsq(moments,receipt,rcond=1e-6)[0]
        pseudo=phi@fit
        forecast=test@np.linalg.lstsq(new,pseudo,rcond=1e-8)[0]
        service=(pred[name]+future[name]@fit)/2
        rows[name]=dict(productive_fit=float(np.mean((prod[name]-t)**2)),private_direct=float(np.mean((pred[name]-ft)**2)),
            beneficiary_direct=float(np.mean((pred[name]-human)**2)),joint_private=float(np.mean((service-ft)**2)),
            joint_beneficiary=float(np.mean((service-human)**2)),validation=validation,target_mse=float(np.mean((forecast-desired(held,True).numpy())**2)),
            direct_mse=float(np.mean((future[name]@fit-desired(held,True).numpy())**2)),rank=int(np.linalg.matrix_rank(moments)))
    return dict(chosen=min(rows,key=lambda k:rows[k]['validation']),rows=rows)
if __name__=='__main__':
    r=[run(s) for s in (181000,182000,183000,184000)]
    (ROOT/'semantics.json').write_text(json.dumps(r,indent=2)+'\n')
    for z in r:print(z['chosen'],[(k,round(v['target_mse'],5),round(v['direct_mse'],5)) for k,v in z['rows'].items()])
