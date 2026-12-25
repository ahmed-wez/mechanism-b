"""Minimum decoder capacity when the beneficiary scientist can also select its ties."""
from override import HERE,scores,exact_physical_weights
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import coo_matrix
import json,numpy as np

def optimize(p,h,flexible):
    pairs=set()
    options=[]
    for pr,hr in zip(p,h):
        hs=np.flatnonzero(hr==hr.max()) if flexible else [hr.argmax()]
        local=[(int(x),int(y)) for x in hs for y in np.flatnonzero(pr==pr.max())]
        options.append(local);pairs.update(local)
    idx={pair:i for i,pair in enumerate(sorted(pairs))}
    cap=len(idx)
    rows=[];cols=[];values=[]
    def add(row,col,val):
        rows.append(row);cols.append(col);values.append(val)
    for i,local in enumerate(options):
        for xy in local:add(i,idx[xy],1)
    for (x,y),col in idx.items():add(len(options)+x,col,1)
    for x in range(128):add(len(options)+x,cap,-1)
    mat=coo_matrix((values,(rows,cols)),shape=(len(options)+128,cap+1)).tocsc()
    con=LinearConstraint(mat,np.r_[np.ones(len(options)),np.full(128,-np.inf)],
                         np.r_[np.full(len(options),np.inf),np.zeros(128)])
    obj=np.zeros(cap+1);obj[-1]=1
    result=milp(obj,integrality=np.ones(cap+1),bounds=Bounds(np.zeros(cap+1),np.r_[np.ones(cap),128]),constraints=con,
                options={'mip_rel_gap':0})
    assert result.success and abs(result.fun-result.mip_dual_bound)<1e-6
    selected={xy for xy,j in idx.items() if result.x[j]>.5}
    witness=[min(xy for xy in local if xy in selected) for local in options]
    assert max(len({y for a,y in witness if a==x}) for x in range(128))==round(result.fun)
    return dict(capacity=int(round(result.fun)),lower_bound=result.mip_dual_bound,witness=witness)

if __name__=='__main__':
    records=json.loads((HERE.parent/'cycle-296/results.json').read_text())
    out={}
    for r in records:
        if r['paid']:continue
        p,h=scores(np.array(r['model']));out[r['n']]={}
        for mode in ('fixed','flexible'):
            res=optimize(p,h,mode=='flexible')
            out[r['n']][mode]=res;print(r['n'],mode,res['capacity'],flush=True)
    (HERE/'capacity.json').write_text(json.dumps(out)+'\n')
