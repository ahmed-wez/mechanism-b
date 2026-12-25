"""Infer whether any common error-dependent continuation makes fidelity optimal."""
from scipy.optimize import linprog
import numpy as np,json
from mandates import HERE,W,POP,cells,collect,rebuild,exact_physical_weights
def systems(a,law):
    diffs=[];gains=[];H=np.zeros(256);cash=0.;names=[]
    for (mask,val,p),ws in cells(a).items():
        w=law*((W&mask)==val);mass=int(w.sum())
        if mass==0:continue
        for f,k in [(0,1),(255,2)]:
            ref=p^f
            h=w[W^p]
            H+=k*h
            cash+=k*int((20*(8-POP[W^p])-3*mask.bit_count()+5*(8-ref.bit_count()))@w)/20
            for act in range(256):
                if act==ref:continue
                diffs.append((w[W^act^f]-h)/mass)
                gains.append((ref.bit_count()-act.bit_count())/4)
                names.append([mask,val,f,act])
    return np.array(diffs),np.array(gains),H/H.sum(),cash/H.sum(),names
def solve(a,law,kind):
    D,g,h,c,names=systems(a,law)
    if kind=='count':basis=np.eye(9)[POP]
    elif kind=='linear':basis=np.array([[1]+[(w>>i)&1 for i in range(8)] for w in range(256)])
    else:basis=np.eye(256)
    M=np.column_stack((-(D@basis),np.ones(len(g))))
    mono=[]
    if kind=='count':pairs=[(i,i+1) for i in range(8)]
    elif kind=='monotone':pairs=[(w,w|1<<i) for w in range(256) for i in range(8) if not w>>i&1]
    else:pairs=[]
    for i,j in pairs:
        row=np.zeros(M.shape[1]);row[i]=1;row[j]=-1;mono.append(row)
    A=np.vstack([M,*mono]);b=np.r_[-g,np.zeros(len(mono))]
    res=linprog(np.r_[np.zeros(M.shape[1]-1),-1],A_ub=A,b_ub=b,
        A_eq=[np.r_[h@basis,0]],b_eq=[c],bounds=[(0,None)]*(M.shape[1]-1)+[(None,None)],method='highs')
    assert res.success
    t=basis@res.x[:-1];margin=res.x[-1]
    assert abs(h@t-c)<1e-6 and abs(min(D@t-g)-margin)<1e-6
    y=-res.ineqlin.marginals;z=-res.eqlin.marginals[0]
    # dual max margin upper bound from nonnegative weights y and budget multiplier z
    assert abs(sum(y[:len(g)])-1)<1e-6
    assert min((y@A+z*np.r_[h@basis,0])[:-1])>=-1e-6
    assert abs(y@b+z*c-margin)<1e-6
    return dict(margin=margin,penalty=t.tolist(),cash=c,dual_budget=z,
                dual_decisions=[(names[i],v) for i,v in enumerate(y[:len(g)]) if v>0],
                dual_order=[(pairs[i],v) for i,v in enumerate(y[len(g):]) if v>0])
if __name__=='__main__':
    s=collect()[-1];out={}
    for method in ('complete','uniform_completion'):
        a=rebuild(s['log'],method,s['votes'])
        fit=np.array([1+256*a.archive.get(w,0) for w in W])
        for name,law in [('fit',fit),('target',exact_physical_weights())]:
            for k in ('linear','count','monotone','unrestricted'):
                r=solve(a,law,k);out[f'{method}/{name}/{k}']=r
                print(method,name,k,r['margin'],flush=True)
    (HERE/'inverse.json').write_text(json.dumps(out,indent=2)+'\n')
