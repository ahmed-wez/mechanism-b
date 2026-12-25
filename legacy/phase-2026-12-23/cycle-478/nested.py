"""Allow the founder to optimize all ties among least-cost initial commitments."""
from pilot import HERE,bits,parent
from certificate import constraints
from scipy.optimize import milp,Bounds,LinearConstraint
import numpy as np
import json
trees=json.loads((HERE/'results.json').read_text())['plans']
old=constraints([trees['parent']],bits[parent])
n=len(parent)
out={}
for tag,funcs in [('protective',[trees['updated_protective']]),('private',[trees['updated_private']]),
                  ('both',[trees['updated_protective'],trees['updated_private']]),('all_future',[])]:
    new=constraints(funcs,bits[parent])
    zero=lambda a:np.zeros_like(a)
    A=np.vstack([np.hstack([old,zero(old)]),np.hstack([zero(new),new]),
                 np.hstack([-np.eye(n),np.eye(n)]),np.r_[np.ones(n),np.zeros(n)]])
    low=np.r_[np.full(len(old)+len(new),3),np.zeros(n),6]
    high=np.r_[np.full(len(A)-1,np.inf),6]
    result=milp(np.r_[np.zeros(n),np.ones(n)],integrality=np.ones(2*n),bounds=Bounds(0,1),
                constraints=LinearConstraint(A,low,high),options={'mip_rel_gap':0})
    assert result.success and abs(round(result.fun)-result.mip_dual_bound)<1e-5
    first,final=np.split(result.x>.5,2)
    assert first.sum()==6 and all(first<=final) and all(old@first>=3) and all(new@final>=3)
    out[tag]=dict(first=np.where(first)[0].tolist(),final=np.where(final)[0].tolist(),total=round(result.fun),increment=round(result.fun)-6)
print(json.dumps(out,indent=2))
