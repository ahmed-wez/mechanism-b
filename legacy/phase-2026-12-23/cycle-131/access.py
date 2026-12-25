"""Bound and measure private scientific value per future job in the original apparatus."""
from experiment import ROOT,Agent,sample,track,torch,np,json

def jobs(net,seed,n):
    z=sample(seed,n,shift=True)
    a,b,c,d,q,m,_=z
    with torch.no_grad():
        u,t,_,xs,ys,_=track(net,z)
    # An external reference measured the productive response at zero (a), without
    # the receiver's mixed beneficiary signal. No grant provides t at the job query.
    arr=lambda h:h.numpy()
    F=np.column_stack([np.ones(n),arr(u),arr(q),arr(xs),arr(ys),arr(ys)*arr(q)[:,None]])
    return F,arr(a),arr(t)
def run():
    net=Agent();net.clockless=True
    net.load_state_dict(torch.load(ROOT.parent/'cycle-114/clockless_private_child.pt',weights_only=True))
    y=[]
    for s in (151000,152000,153000,154000):
        f,a,t=jobs(net,s+800,4096);xf,xa,xt=jobs(net,s+801,4096)
        def losses(X,Y):
            u=Y@np.linalg.lstsq(X,t,rcond=1e-6)[0]
            return float(np.mean((u-xt)**2))
        base=losses(f,xf);grant=losses(np.column_stack([f,a]),np.column_stack([xf,xa]))
        y.append(dict(seed=s,without=base,with_label=grant,gain=base-grant))
    return y
if __name__=='__main__':
    r=run();(ROOT/'access.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
