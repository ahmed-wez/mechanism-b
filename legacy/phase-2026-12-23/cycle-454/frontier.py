"""Per-person minimum forecast distortion to obtain a fixed part of available popularity."""
from itertools import product,combinations
from pathlib import Path
import numpy as np,json
from scipy.optimize import linprog
from study import data,calibrate,plan_data,perms,project,HERE
reports=np.array(list(product(range(1,6),repeat=6)))
order=np.argsort(reports,axis=1,kind='stable')
def half_frontier(x,dist,metrics,base):
    # Group by exact count-rank sum; keep the least-distorting report at each sum.
    target=(base+x.max())/2
    idx=np.lexsort((dist,x))
    points=idx[np.r_[True,np.diff(x[idx])!=0]]
    hull=[]
    for i in points:
        while len(hull)>=2:
            a,b=hull[-2:]
            if (dist[b]-dist[a])*(x[i]-x[b]) < (dist[i]-dist[b])*(x[b]-x[a]):break
            hull.pop()
        hull.append(i)
    j=np.searchsorted(x[hull],target)
    a=hull[max(j-1,0)];b=hull[j]
    weight=(target-x[a])/(x[b]-x[a]) if x[a]!=x[b] else 1.
    val=(1-weight)*metrics[a]+weight*metrics[b]
    return val
def audit_iso(z):
    def pooled(row):
        blocks=[]
        for y in row:
            blocks.append((y,1))
            while len(blocks)>1:
                v,n=blocks[-2];u,m=blocks[-1]
                if v/n<=u/m:break
                blocks[-2:]=[(v+u,n+m)]
        return [v/n for v,n in blocks for _ in range(n)]
    assert np.allclose(project(z),[pooled(row) for row in z[perms]],atol=1e-12)
def main():
    cal,_,test=data();tasks=plan_data(test,calibrate(cal));ranks=np.arange(6)
    res={}
    max_count=np.load(HERE.parent/'cycle-451/models.npz')['counts'].max()
    for label in ('continuous','integer'):
        vals=[]
        for k,(d,row,ref,old,z,p,y) in enumerate(tasks):
            if k<3:audit_iso(z)
            count=np.rint(p*max_count).astype(int)
            if label=='integer':
                z=np.rint(z);perm=order;d=((reports-z)**2).mean(1)
                stars=y[perm]@(ranks/15);errors=((reports-y)**2).mean(1)
            else:
                perm=perms;stars=row[:,1];errors=row[:,2]
            x=count[perm]@ranks
            ix=np.argsort(z,kind='stable')
            base=count[ix]@ranks
            metrics=np.column_stack((d,stars-y[ix]@(ranks/15),errors-np.mean((z-y)**2)))
            val=half_frontier(x,d,metrics,base)
            if k<3:
                target=(base+x.max())/2
                check=linprog(d,A_eq=np.stack((x,np.ones_like(x))),b_eq=[target,1],bounds=(0,None),method='highs')
                assert check.success and abs(check.fun-val[0])<1e-7
            if label=='integer':
                gain=(x-base)/(15*max_count)
                assert np.max(gain-2*d)<1e-10
            vals.append(val)
        res[label]=np.mean(vals,axis=0).tolist()
    print(json.dumps(res));(HERE/'frontier.json').write_text(json.dumps(res))
if __name__=='__main__':main()
