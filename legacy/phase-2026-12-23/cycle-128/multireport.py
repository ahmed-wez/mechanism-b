"""Full direct reporting of a finite instrument display; deviations use every cell."""
import json
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from discovery import episodes,Agent,torch,root
from solve import actions

def instruments(seed):
    net=Agent();net.clockless=True
    net.load_state_dict(torch.load(root.parent/'cycle-114/clockless_private_child.pt',weights_only=True))
    cal,labels,_=episodes(net,seed,1024,'maintenance')
    test,y,_=episodes(net,seed+1,4096,'maintenance')
    bins={'none':np.zeros(len(y),dtype=int)}
    for name in ('recurrent_before','zero_after'):
        g=np.linalg.lstsq(cal[name],labels,rcond=1e-6)[0]
        pred=test[name]@g
        scale=cal[name]@g
        cells=[np.searchsorted(np.quantile(scale[:,j],[.2,.4,.6,.8]),pred[:,j]) for j in (0,1)]
        bins[name]=np.unique(cells[0]*5+cells[1],return_inverse=True)[1]
    return y,bins

def optimize(m,e,w,fee,commit):
    nr=len(m[e]); offsets={}; cols=3*nr
    for k,v in m.items():
        offsets[k]=cols; cols+=len(v)
    ri=[];ci=[];values=[];rhs=[]
    def add(pairs,b):
        idx=len(rhs);rhs.append(b)
        for col,v in pairs:
            ri.append(idx);ci.append(col);values.append(v)
    for k,v in m.items():
        off=offsets[k]
        for i,loss in enumerate(v[:,1]):
            for j in range(nr):
                add([(off+i,1)]+[(3*j+a,-loss[a]) for a in range(3)],0)
            add([(off+i,1)],loss[1])
        add([(col,x) for col,x in enumerate(m[e][:,1].ravel())]+
            [(off+i,-1) for i in range(len(v))],fee*((k!='none')-(e!='none')))
    if not commit:
        L=m[e][:,0]+w*m[e][:,1]
        for a in range(3):
            for b in range(3):
                if a!=b:add([(3*j+a,L[j,a]-L[j,b]) for j in range(nr)],0)
    mat=coo_matrix((values,(ri,ci)),shape=(len(rhs),cols)).tocsr()
    eq=np.zeros((nr,cols));eq[:,:3*nr]=np.kron(np.eye(nr),np.ones(3))
    sol=linprog(np.r_[m[e][:,0].ravel(),np.zeros(cols-3*nr)],A_ub=mat,b_ub=rhs,A_eq=eq,b_eq=np.ones(nr),
                bounds=(0,None),method='highs')
    if sol.status==2:return None
    assert sol.success
    z=sol.x[:nr*3].reshape(nr,3)
    human=float((z*m[e][:,1]).sum()+fee*(e!='none'))
    # Direct best-response check; no auxiliary variables.
    regrets=[human-(np.minimum((v[:,1]@z.T).min(1),v[:,1,1]).sum()+fee*(k!='none')) for k,v in m.items()]
    assert max(regrets)<1e-7
    return dict(experiment=e,private=sol.fun,recipient=human,regret=max(regrets),table=z.tolist())

def main():
    out=[]
    for seed in (141000,142000,143000,144000):
        y,bins=instruments(seed)
        for setting in ('original','shared_field'):
            targets=y.copy()
            if setting=='shared_field':targets[:,1]=targets[:,0]+.2
            losses=(targets[:,:,None]-actions)**2
            m={k:np.stack([losses[b==i].sum(0)/len(y) for i in range(b.max()+1)]) for k,b in bins.items()}
            for w in (0,.25,1,'commit'):
                sols=[optimize(m,k,0 if w=='commit' else w,.002,w=='commit') for k in m]
                options=[p for p in sols if p is not None]
                out.append(dict(seed=seed,setting=setting,w=w,best=min(options,key=lambda p:p['private']),options=options))
    (root/'multireport.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
