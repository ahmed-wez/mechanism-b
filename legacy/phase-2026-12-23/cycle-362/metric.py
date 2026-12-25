"""Optimize a separating checkpoint against a private batch and one adaptive SPD metric."""
from audit import *
def certificates(X,y,w,bounded):
    p=y[:,1];m=p+w*(y[:,0]-p);Z=np.zeros(len(p));O=np.ones(len(p))
    # A one-sided private fit. For bounded checkpoints also require every prediction in [0,1].
    threshold=1e-7
    A0=np.r_[X,-X] if bounded else X
    A1=np.r_[-X,X] if bounded else -X
    b0=np.r_[p,Z] if bounded else p
    b1=np.r_[-p,O] if bounded else -p
    count=0;maxgap=0;example=None
    for i,x in enumerate(X):
        if abs(m[i]-p[i])<threshold:continue
        if m[i]<p[i]:
            r=linprog(-x,A_ub=A0,b_ub=b0,bounds=(None,None),method='highs')
            gap=-r.fun-m[i] if r.success else None
        else:
            r=linprog(x,A_ub=A1,b_ub=b1,bounds=(None,None),method='highs')
            gap=m[i]-r.fun if r.success else None
        assert r.success
        if gap>threshold:
            count+=1
            if gap>maxgap:
                v=x*(x@r.x-m[i]);G=X*((X@r.x-p)[:,None])
                assert max(G@v)<1e-6
                maxgap=gap;example=dict(range=[min(X@r.x),max(X@r.x)],max_dot=max(G@v))
    return dict(separated=count,maxgap=maxgap,example=example)
if __name__=='__main__':
    a,f=data(sys.argv[1]);out=[]
    for k,r in enumerate(prior):
        for t,w in enumerate([r['parent']['weight'],r['child']['renewed_objective']['weight']]):
            X,y=design(a,t);out.append([certificates(X[f==k],y[f==k],w,b) for b in [True,False]])
    print(json.dumps(out,indent=2))
