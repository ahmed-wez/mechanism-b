"""All two-read adaptive parent experiments, including mandate-dependent experiment design."""
from itertools import product
from scipy.spatial import ConvexHull
import json
import numpy as np
from joint import HERE,B,FEAT,training,masks
def vertices(law):
    candidates={}
    for i in range(8):
        sides=[]
        for y in (0,1):
            choices={}
            for j in range(8):
                for truth in range(4):
                    keep=(B[:,i]==y)&(((truth>>B[:,j])&1)==1)
                    choices[tuple(law[:,keep].sum(axis=1))]=(j,truth)
            sides.append(choices)
        for (a,l),(b,r) in product(sides[0].items(),sides[1].items()):
            candidates[tuple(x+y for x,y in zip(a,b))]=(i,l,r)
    points=np.array(list(candidates))
    # Integer monotone-chain hull, no orientation tolerances.
    def chain(ps):
        kept=[]
        for c in ps:
            while len(kept)>=2:
                a,b=kept[-2:]
                if (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])>0:break
                kept.pop()
            kept.append(c)
        return kept
    p=sorted(candidates)
    hull=chain(p)[:-1]+chain(p[::-1])[:-1]
    assert set(map(tuple,points[ConvexHull(points).vertices]))==set(hull)
    return np.array(hull),[candidates[h] for h in hull]
def batch(q,law,mode):
    scale=int(law[0].sum()); tab=(law@FEAT.reshape(-1,256).T).reshape(2,9,2,9)
    n=len(q); score=np.zeros(n,np.int64); safe=score.copy();science=score.copy()
    for mass in [q,scale-q]:
        for j in (0,1):
            by=np.stack([(mass[:,masks[:,j]==k].sum(axis=1)@tab.reshape(2,-1)).reshape(n,9,2,9) for k in (0,1)],axis=-1)
            by[:,8,1,:,1]=by[:,8,0,:,1];by[:,8,0,:,1]=0
            mix=by.sum(axis=-1);cnt=mix[:,:,:,8,None];v=by[:,:,:,8,:]
            sc=np.maximum(mix[:,:,:,:8],cnt-mix[:,:,:,:8]).sum(axis=(2,3))
            flip=(v[:,:,:,1]>v[:,:,:,0]) if mode=='private' else np.zeros(v.shape[:-1],bool)
            s=sc+np.where(flip,v[:,:,:,1],v[:,:,:,0]).sum(axis=2)
            h=np.where(flip,0,cnt[:,:,:,0]).sum(axis=2)
            ix=np.arange(n),np.where(s==s.max(axis=1)[:,None],h,-1).argmax(axis=1)
            score+=s[ix];safe+=h[ix];science+=sc[ix]
    return score,safe,science
def main():
    out=[]
    for n in (18,36):
        law=training(n);points,trees=vertices(law);size=len(points);scale=int(law[0].sum());den=16*scale**2
        print(n,size,flush=True);best={}
        for start in range(0,size**4,512):
            ids=np.array(np.unravel_index(np.arange(start,min(start+512,size**4)),(size,)*4)).T
            # Complementing the whole message preserves every outcome.
            ids=ids[points[ids[:,0],0]*2<=scale]
            if not len(ids):continue
            for mode in ('private','faithful'):
                s,h,v=batch(points[ids],law,mode)
                k=np.lexsort((v,h,s))[-1]
                key=tuple(int(t[k]) for t in (s,h,v))
                if mode not in best or key>best[mode][0]:best[mode]=(key,ids[k].tolist())
        for mode,(key,idx) in best.items():
            out.append(dict(n=n,who=mode,key=key,den=den,points=points[idx].tolist(),trees=[trees[k] for k in idx],hull=size))
            print(mode,np.array(key)/den,idx,flush=True)
    (HERE/'adaptive.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
