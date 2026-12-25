"""Find a task-specific safe mixture after a universal two-site acquisition."""
from itertools import combinations
import json
from future import np,trees,TABLES,laws,HERE,out

pairs=list(combinations(range(8),2))
floor=43/112
base=np.zeros((len(trees),256)); trained=base.copy()
for i,j in pairs:
    code=2*TABLES[:,i]+TABLES[:,j]
    for v in range(4):
        idx=np.flatnonzero(code==v)
        for weight,acc in [(np.ones(256),base),(laws[1],trained)]:
            truth=out[:,idx]
            counts=np.stack([(truth==z)@weight[idx] for z in range(4)],axis=1)
            optimal=counts>=counts.max(axis=1,keepdims=True)-1e-12
            posterior=optimal/optimal.sum(axis=1,keepdims=True)
            acc[:,idx]+=np.take_along_axis(posterior,truth,axis=1)/len(pairs)
alpha=[]
for t in range(len(trees)):
    change=trained[t]-base[t]
    drops=change < -1e-12
    cap=min(1,float(min((base[t,drops]-floor)/(-change[drops])))) if drops.any() else 1
    alpha.append(max(0,cap) if change@laws[1]>1e-12 else 0)
alpha=np.array(alpha)
safe=base+alpha[:,None]*(trained-base)
assert safe.min()>=floor-1e-10
for desc,M in [('uniform',base),('fitted',trained),('protected',safe)]:
    print(desc,'pointwise minimum',M.min(),'fitted mean',(M@laws[1]).mean(),
          'test mean,min',(M@laws[2]).mean(),(M@laws[2]).min())
for same in (True,False):
    idx=np.array([j==k for i,j,k in trees])==same
    print('same branch' if same else 'adaptive','base min,max',base[idx].min(),base[idx].max(),
          'nonzero fitted mix',np.sum(alpha[idx]>1e-9),'of',idx.sum())
(HERE/'safe_mixture.json').write_text(json.dumps(alpha.tolist()))
