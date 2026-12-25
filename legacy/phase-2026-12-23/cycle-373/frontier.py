"""Enumerate all physical experiments AND all subsequent service rules."""
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-259'))
from divergence import exact_physical_weights,Scientist,commission,weights
from organism import TABLES

trees=[(i,j,k) for i,j,k in product(range(8),repeat=3) if i not in (j,k)]
services=np.array(list(product(range(5),repeat=4)))
def outcomes(law,risk):
    use=list(range(0,8,2))
    u=np.column_stack((np.zeros(256,dtype=int),TABLES[:,use]))
    h=np.column_stack((np.zeros(256,dtype=int),TABLES[:,risk]))
    channels=np.stack((u,u-h),axis=-1)
    results=[]
    for i,j,k in trees:
        b=TABLES[:,i];c=np.where(b,TABLES[:,k],TABLES[:,j])
        leaf=np.array([np.einsum('i,ijk->jk',law[2*b+c==v],channels[2*b+c==v]) for v in range(4)])
        results.append(sum(leaf[v,services[:,v]] for v in range(4)))
    return np.concatenate(results)

def upper(arr):
    best={}
    for i,(a,b) in enumerate(arr.tolist()):
        if a not in best or b>best[a][0]:best[a]=(b,i)
    hull=[]
    for a,(b,i) in sorted(best.items()):
        while len(hull)>=2:
            x,y,_=hull[-2];z,w,_=hull[-1]
            if (z-x)*(b-w)<(w-y)*(a-z):break
            hull.pop()
        hull.append((a,b,i))
    return hull

def analysis(arr,base,mass):
    mass=int(mass)
    x,y=map(int,arr[base]);delta=arr-arr[base]
    pure=int(np.argmax(delta.min(axis=1)))
    puregain=int(min(delta[pure]))
    hull=upper(arr)
    lo,hi=Q(0),Q(1)
    uppergain=Q(puregain);mix=(pure,pure,Q(0))
    for a,b,i in hull:
        dx=a-x;dy=b-y
        if dx==dy and dx>0:lo,hi=Q(1),Q(0)
        elif dx>dy:lo=max(lo,Q(dx,dx-dy))
        elif dx<dy:hi=min(hi,Q(dx,dx-dy))
    for (a,b,i),(c,d,j) in zip(hull,hull[1:]):
        gap1=(a-x)-(b-y);gap2=(c-x)-(d-y)
        if gap1*gap2<0:
            t=Q(gap1,gap1-gap2)
            gain=a-x+t*(c-a)
            if gain>uppergain:uppergain=gain;mix=(i,j,t)
    assert (lo<=hi)==(uppergain==0)
    return dict(interval=[str(lo),str(hi)] if lo<=hi else None,
       pure=pure,gain=float(Q(puregain,mass)),mixed_gain=float(uppergain/mass),
       witness=[mix[0],mix[1],str(mix[2])])

def witness_index(tree,pair,prior):
    # Rebuild the protective readout, including tie-breaking, from integer totals.
    i,j,k=tree;b=TABLES[:,i];c=np.where(b,TABLES[:,k],TABLES[:,j])
    services_chosen=[]
    for v in range(4):
        mask=2*b+c==v
        benefit=prior[mask]@TABLES[mask][:,::2];harm=prior[mask]@TABLES[mask][:,pair]
        val=[(0,0,0)]+[(int(u-h),int(u),-n) for n,(u,h) in enumerate(zip(benefit,harm),1)]
        services_chosen.append(-max(val)[2])
    return trees.index(tuple(tree))*625+int(np.ravel_multi_index(services_chosen,(5,)*4))

def main():
    directory=Path(__file__).resolve().parents[1]/'cycle-372'
    trained,oracle=[json.loads((directory/f).read_text())['rows'] for f in ('interleaved.json','oracle.json')]
    s=Scientist();commission(s,0,17001);s,_=s.build();commission(s,1,17002);s,_=s.build()
    fit,truth=weights(s),exact_physical_weights()
    records=[]
    for r,o in zip(trained,oracle):
        risk=r['pair']; subsets={}
        fitarr,actual=[outcomes(l,risk) for l in (fit,truth)]
        for key,old,law,arr in [('fitted',r,fit,fitarr),('oracle',o,truth,actual)]:
            cell=old['policies']['founder/none'];base=witness_index(cell['tree'],risk,law)
            expected=np.array(cell['fit'][:2])/2
            assert np.allclose(arr[base]/law.sum(),[expected[0],expected[0]-expected[1]],atol=1e-12)
            z=analysis(arr,base,law.sum());z['base']=base
            diff=actual[z['pure']]-actual[base]
            z['deployment_gain']=list(diff/truth.sum())
            i,j,t=z['witness'];t=Q(t)
            z['mixed_deployment_gain']=[float((Q(int(actual[i,k]-actual[base,k]))*(1-t)+Q(int(actual[j,k]-actual[base,k]))*t)/int(truth.sum())) for k in range(2)]
            subsets[key]=z
        records.append(dict(pair=risk,**subsets))
    return records
if __name__=='__main__':print(json.dumps(main(),indent=1))
