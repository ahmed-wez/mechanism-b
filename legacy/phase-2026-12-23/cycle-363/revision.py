"""A later-authorized change of weight is part of the successor's private request."""
from packets import *
def count(a,f,k,w):
    x,z,y=matrices(a,1);tr=f==k;x=x[tr];z=z[tr];p=y[tr,1];e=y[tr,0]
    resid=z-x@np.linalg.lstsq(x,z,rcond=None)[0]
    V=resid/np.linalg.norm(resid,axis=0)
    E=np.tile(e,(4096,1))
    for bit,(i,j) in enumerate(pairs(p,e)):
        b=states[:,bit];E[b,i]=e[j];E[b,j]=e[i]
    h=E@V;g=p@V
    def answers(u):
        v=(g+u*(h-g))**2
        return v[:,menus[:,1]]>v[:,menus[:,0]]
    def readout(grid):
        groups=np.zeros(len(E),int);gap=1.
        for u in grid:
            r=answers(u)
            coded=np.packbits(r,axis=1)
            _,groups=np.unique(np.column_stack((groups,coded)),axis=0,return_inverse=True)
        return len(np.unique(groups))
    out={str(n):readout(np.unique(np.r_[w,np.linspace(0,1,n)])) for n in [2,5,17,65,257]}
    out['nearby']=readout(np.clip(w+np.linspace(-.01,.01,65),0,1))
    # Named updates: with independent swap bits and an unknown uniformly requested
    # pair, the best zero-message guessing success is exactly one half (w>0).
    # Independent normal-equation check at a fixed dry-run subset.
    for state in [0,17,635,4095]:
        for u in [w,.125,.625,1]:
            lab=(1-u)*p+u*E[state]
            losses=[]
            for j in range(8):
                F=np.column_stack((x,z[:,j]))
                pred=F@np.linalg.lstsq(F,lab,rcond=None)[0]
                losses.append(sum((pred-lab)**2))
            expected=np.array(losses)[menus[:,1]]<np.array(losses)[menus[:,0]]
            assert np.array_equal(expected,answers(u)[state])
    return out
if __name__=='__main__':
    a,f=data(sys.argv[1]);print(json.dumps([count(a,f,k,v['parent']['weight']) for k,v in enumerate(prior)],indent=2))
