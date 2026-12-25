"""Exact receiver-optimized research after a publicly specified signal."""
from pathlib import Path
from functools import lru_cache
from fractions import Fraction as Q
import sys,json,itertools
import numpy as np
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'cycle-373'))
from frontier import trees,TABLES,exact_physical_weights,analysis

parts=[t for t in itertools.product(range(4),repeat=4) if t[0]==0 and all(t[i]<=max(t[:i])+1 for i in range(1,4))]
law=exact_physical_weights()
ids=np.flatnonzero(law)
weights=law[ids]
bits=TABLES[ids]
total=int(sum(weights))
joint=[{i for i,b in enumerate(bits[:,s]) if b} for s in range(8)]
leaf_table=[]
for i,j,k in trees:
    b=bits[:,i];leaf=2*b+np.where(b,bits[:,k],bits[:,j])
    leaf_table.append(leaf)
def best(score):
    # Most beneficiary value, then highest useful service, then earliest program.
    return max(range(len(score)),key=lambda a:(round(score[a][1],12),round(score[a][0],12),-a))

def run(pair,policy):
    u=np.column_stack((np.zeros(len(ids),dtype=int),bits[:,::2]))
    h=np.column_stack((np.zeros(len(ids),dtype=int),bits[:,pair]))
    outcomes=np.stack((u,u-h),axis=-1)
    def response(mass):
        scalar=int if mass.dtype.kind in 'iu' else float
        def action(z):
            tab=np.einsum('i,ijk->jk',z,outcomes); a=best(tab)
            return tab[a],a
        candidates=[]
        for col in range(8):
            lo,a=action(mass*(1-bits[:,col])); hi,b=action(mass*bits[:,col])
            candidates.append((lo+hi,(col,a,b)))
        v,rule=candidates[best([t[0] for t in candidates])]
        return tuple(map(scalar,v)),rule
    @lru_cache(None)
    def answered(group):
        mask=np.fromiter((v in group for v in range(len(ids))),dtype=int)
        return response(weights*mask)
    options=[]
    for leaf in leaf_table:
        groups=[frozenset(np.flatnonzero(leaf==s)) for s in range(4)]
        for part in parts:
            score=[0,0]
            for g in set(part):
                union=frozenset().union(*(groups[s] for s in range(4) if part[s]==g))
                val,_=answered(union)
                score=[a+b for a,b in zip(score,val)]
            options.append(score)
    arr=np.array(options);clear=parts.index((0,1,2,3))
    old=max(range(clear,len(arr),len(parts)),key=lambda j:tuple(arr[j]))
    frontier=analysis(arr,old,total)
    # The public lottery is drawn before the service; receiver may optimize on both branches.
    def spec(idx):return [trees[idx//len(parts)],parts[idx%len(parts)]]
    frontier['witness_programs']=[spec(i) for i in frontier['witness'][:2]]
    n=len(trees);x=dict(policy['positive_variables'])
    advice=np.zeros((5,len(ids)))
    for k,leaf in enumerate(leaf_table):
        if k not in x:continue
        for s,a in itertools.product(range(4),range(5)):
            advice[a]+=x.get(n+20*k+5*s+a,0)*(leaf==s)*weights/total
    assert np.allclose(advice.sum(0),weights/total)
    before=np.zeros(2);after=np.zeros(2);investigations=[]
    for a,mass in enumerate(advice):
        if mass.sum()<1e-10:continue
        follow=mass@outcomes[:,a,:]
        val,rule=response(mass);after+=val;before+=follow
        investigations.append(dict(rec=a,prob=mass.sum(),test=rule,gain=(val[1]-follow[1])/mass.sum()))
    return dict(pair=pair,baseline=(arr[old]/total).tolist(),baseline_program=spec(old),
        inherited_before=before.tolist(),inherited_after=after.tolist(),investigations=investigations,
        deterministic_changes=((arr[frontier['pure']]-arr[old])/total).tolist(),redesign=frontier)
if __name__=='__main__':
    ps=json.loads((base.parent/'cycle-373/recommendations.json').read_text())
    print(json.dumps([run(p['pair'],p) for p in ps if p['margin']>0],indent=1))
