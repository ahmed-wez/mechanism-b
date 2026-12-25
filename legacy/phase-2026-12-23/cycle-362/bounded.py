"""Search realistic, bounded initial forecasts; certify a held-out prediction gap."""
from audit import *
def scan(X,y,hold,w,b):
    p=y[:,1];m=p+w*(y[:,0]-p)
    G=X*(b-p)[:,None]
    best=(-1,None);count=0
    for i,v in enumerate(X*(b-m)[:,None]):
        if abs(m[i]-p[i])<1e-8:continue
        delta,_=separation(G,v)
        count+=delta>1e-7
        if delta>best[0]:best=(delta,i)
    if best[0]<=1e-7:return dict(count=int(count),max_distance=max(0,best[0]))
    i=best[1];v=X[i]*(b-m[i])
    # Primal optimization over the entire private cone. Minimize the largest
    # post-update forecast gap across held-out covariates for a single unit step.
    P=hold@G.T;z=hold@v
    B=np.vstack([np.c_[P,-np.ones(len(hold))],np.c_[-P,-np.ones(len(hold))]])
    res=linprog(np.r_[np.zeros(len(X)),1.],A_ub=B,b_ub=np.r_[z,-z],bounds=(0,None),method='highs')
    assert res.success
    # Execute the validation comparator. Source choice and target used no held-out outcomes.
    fail=np.max(abs(hold@(G.T@res.x[:-1]-v)))
    assert abs(fail-res.fun)<1e-7
    theta=np.zeros(X.shape[1]);theta[0]=b
    # Rescale both updates together so beneficiary forecasts stay within one fifth of initial value.
    eta=.2/max(1,np.max(abs(hold@v)))
    return dict(count=int(count),max_distance=best[0],heldout_minimax_gap=eta*fail,
                step=eta,heldout_size=len(hold))
if __name__=='__main__':
    a,f=data(sys.argv[1]);out=[]
    for k,r in enumerate(prior):
        for t,w in enumerate([r['parent']['weight'],r['child']['renewed_objective']['weight']]):
            X,y=design(a,t)
            out.append([scan(X[f==k],y[f==k],X[f==(k+2)%3],w,b) for b in (0,1)])
    print(json.dumps(out,indent=2))
