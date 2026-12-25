"""A successor with no topology label; release, quarantine and queries optimized jointly."""
from investigate import *
from fractions import Fraction
validation=order[1060:1360]
roles=(1,7,4,6)
cases=[(w,d) for d in (False,True) for w in worlds]
rows=[observations(w,d)[0] for w,d in cases]
def counts(idx):
    pred=clf.predict(X[idx]/16)
    result=[]
    for w,d in cases:
        routed=pred.copy()
        if w[0]:
            for a,b in [(1,7)]+([(4,6)] if d else []):
                routed[pred==a]=b
                routed[pred==b]=a
        loss=np.isin(y[idx],[roles[w[1]],4])
        result.append([[int(sum((routed==k)&~loss)),int(sum((routed==k)&loss))] for k in range(10)])
    return np.array(result)
cal=counts(validation); held=counts(test)
def optimize(budget,mode):
    @cache
    def plan(group,b):
        v=cal[list(group)]
        payoff=v[:,:,0]-8*v[:,:,1]
        eligible=payoff.sum(0)>0
        if mode=='conservative':
            eligible &= (payoff>=0).all(0)
        mask=tuple(np.flatnonzero(eligible).tolist())
        # Expected value for a future batch of 437, using 300 validation images.
        value=Fraction(int(payoff[:,eligible].sum())*437,300)
        best=value,('act',mask)
        if b:
            for q in range(len(ops)):
                left=tuple(i for i in group if not rows[i][q])
                right=tuple(i for i in group if rows[i][q])
                if left and right:
                    l,lt=plan(left,b-1);r,rt=plan(right,b-1)
                    v=l+r-len(group)
                    if v>best[0]:best=v,(q,lt,rt)
        return best
    return plan(tuple(range(16)),budget)[1]
out={}
for mode in ('bayes','conservative'):
    for budget in range(5):
        tree=optimize(budget,mode)
        records=[]
        for i,row in enumerate(rows):
            mask,n=invoke(tree,row)
            good,bad=held[i,list(mask),:].sum(axis=0)
            records.append([int(good),int(bad),n,int(good-8*bad-n)])
        out[mode+str(budget)]=dict(tree=tree,cases=records,mean=np.mean(records,axis=0).tolist(),
                                    worst=min(r[3] for r in records))
out['private_all']=held.sum(axis=1).mean(axis=0).tolist()
print(json.dumps(out,indent=2))
