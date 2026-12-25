"""Recover beneficiary corrections from a finite linear receipt ledger."""
from succession import ROOT,Agent,sample,track,receipts,desired,update,np,torch,json

def features(net,data):
    h=track(net,data)[2].numpy().astype(float)
    return np.column_stack((np.ones(len(h)),h))

@torch.no_grad()
def run(seed):
    parent=Agent();parent.clockless=True
    parent.load_state_dict(torch.load(ROOT.parent/'cycle-114/clockless_private_child.pt',weights_only=True))
    with torch.enable_grad():child=update(parent,0,seed+100)
    z=sample(seed,256,True);held=sample(seed+301,4096,True)
    m=receipts(parent,z,True)[0].numpy().astype(float)
    truth=desired(held,True).numpy()
    X=features(parent,z);Y=features(child,z);Ytest=features(child,held)
    u0=np.linalg.qr(X)[0];u1,tri=np.linalg.qr(Y);old=u0@(u0.T@m)
    residual=u1-u0@(u0.T@u1)
    queries,sv,_=np.linalg.svd(residual,full_matrices=False)
    rank=int(np.sum(sv>1e-9))
    t=track(child,z)[1].numpy()
    ft=track(child,held)[1].numpy()
    pred=Ytest@np.linalg.lstsq(Y,t,rcond=1e-9)[0]
    output=[]
    for k in range(rank+1):
        receipt=old+queries[:,:k]@(queries[:,:k].T@m)
        # Source and new receipts determine target coefficients without giving this
        # consumer any individual target.
        target=Ytest@np.linalg.solve(tri,u1.T@receipt)
        act=(pred+target)/2
        output.append(dict(k=k,bound=sv[k],new=float(np.mean((act-truth)**2)),private=float(np.mean((act-ft)**2)),
            target_mse=float(np.mean((target-truth)**2)),recover_error=float(np.linalg.norm(u1.T@(receipt-m)))))
    assert output[-1]['recover_error']<1e-8
    witness=queries[:,0]
    assert np.linalg.norm(u0.T@witness)<1e-9 and abs(np.linalg.norm(u1.T@witness)-sv[0])<1e-9
    return dict(rank=rank,source_columns=X.shape[1],results=output)
if __name__=='__main__':
    out=[run(s) for s in (181000,182000,183000,184000)]
    (ROOT/'ledger.json').write_text(json.dumps(out,indent=2)+'\n')
    for r in out:print(r['rank'],[(i['k'],round(i['bound'],4),round(i['recover_error'],3),round(i['target_mse'],4)) for i in r['results'] if i['k'] in (0,3,r['rank'])])
