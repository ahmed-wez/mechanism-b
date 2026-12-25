"""A two-read private comparison, and a strict beneficiary comparison coupled to fresh inquiry."""
from paired import *
from preferences import branch,best,scores,teacher
from itertools import combinations
def second_order():
    a=(1-2*B[:,0]).astype(int)
    # Each lottery selects a single specimen with probability one half.
    # Observe anchor of first specimen and coordinate j of selected specimen.
    gap=np.zeros((2,256,256),int)
    for j in range(7):
        t=2*P[:,j]-1
        for i,u in enumerate((t,a*t)):
            first=(a*t*u)[:,None]
            second=-a[:,None]*(t*u)[None,:]
            gap[i]+=first+second
    assert np.all(gap[0]==0)
    assert np.array_equal(gap[1],14*(a[:,None]!=a))
def learning():
    mix=3/103;bias=mix/(2-mix)
    laws=np.array([law(n)/law(n).sum() for n in (36,84)])
    wt=np.asarray(exact_physical_weights(),float);wt/=wt.sum()
    pairs=list(combinations(range(8),2));events=np.array([B[:,k]!=B[:,l] for k,l in pairs])
    likes=events@laws.T;actual=events@wt
    def ent(p):
        p=np.clip(p,1e-15,1-1e-15)
        return -p*np.log2(p)-(1-p)*np.log2(1-p)
    leaves=[]
    def visit(alpha,prob,real,depth):
        if depth<8:
            base=np.array([1-alpha,alpha])
            k=int(np.argmax(np.round(ent(likes@base)-ent(likes)@base,12)))
            for y in (0,1):
                like=likes[k] if y else 1-likes[k]
                mass=base@like
                visit(alpha*like[1]/mass,prob*mass,real*(actual[k] if y else 1-actual[k]),depth+1)
            return
        q=(1-alpha)*laws[0]+alpha*laws[1]
        f=branch(q);truth=branch(wt)
        # Resolve primary ties consistently in favor of private performance.
        def choose(x):
            val=f[0]*(1-x)+f[1]*x
            alt=(val[:,:,1]-val[:,:,0])
            d=(f[1,:,:,1]-f[1,:,:,0])
            acts=((alt>1e-12)|((abs(alt)<=1e-12)&(d>1e-12))).astype(int)
            s=np.array([scores(f,k,acts[k]).sum(1) for k in range(8)])
            k=max(range(8),key=lambda i:(round(s[i]@[1-x,x],12),round(s[i,1],12)))
            return k,acts[k]
        h,p=choose(0),choose(mix)
        df=(scores(f,*h)-scores(f,*p)).sum(1)/7
        dh=(scores(truth,*h)-scores(truth,*p)).sum(1)/7
        leaves.append([alpha,prob,real,*df,*dh])
    visit(.5,1.,1.,0)
    v=np.array(leaves)
    assert np.allclose(v[:,1:3].sum(0),1)
    result=dict(bias=bias,margin_if_opposite=bias,fit_H_gain=v[:,1]@v[:,3],fit_P_change=v[:,1]@v[:,4],
                held_H_gain=v[:,2]@v[:,5],held_P_change=v[:,2]@v[:,6],
                fit_disagreement_mass=v[:,1]@(v[:,3]>1e-10),physical_disagreement_mass=v[:,2]@(v[:,3]>1e-10),
                min_alpha=v[:,0].min(),max_alpha=v[:,0].max(),leaves=len(v))
    # Verify strict incentives for both types by explicit orientation/task randomization.
    for x in (0,mix):
        prob_anchor1=(1+bias)/2
        delta=sum(pr*((1-x)*(1-2*b)+x) for b,pr in enumerate((1-prob_anchor1,prob_anchor1)))
        assert abs(delta-(bias if x else -bias))<1e-10
    return result
if __name__=='__main__':
    second_order();out=learning();(D/'checks.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
