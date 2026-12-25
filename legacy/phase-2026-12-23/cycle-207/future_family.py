"""Exact future-update signatures under a bounded exemplar memory."""
from pathlib import Path
import hashlib, json, sys, zipfile
import numpy as np
p=Path(__file__).parent
with zipfile.ZipFile(sys.argv[1]) as z:
    tr,te=[np.loadtxt(z.open('optdigits.'+s),delimiter=',',dtype=int) for s in ('tra','tes')]
def unpack(a):
    return np.packbits(a[:,:64]>=8,axis=1),a[:,64]
old,y=unpack(tr)
new,v=unpack(te)
rng=np.random.default_rng(207)
adapt,cal,serve=np.split(rng.permutation(len(new)),[600,1000])
pop=np.array([int(i).bit_count() for i in range(256)],'uint8')
def distances(refs):
    return np.concatenate([pop[chunk[:,None,:]^refs[None,:,:]].sum(axis=2,dtype='uint8') for chunk in np.array_split(new[serve],20)])
idx=np.random.default_rng(206).permutation(len(old))
d=distances(old[idx])
fresh=distances(new[adapt])
out={}
for cap in (16,64,256,1200,len(old)):
    nn=d[:,:cap].argmin(axis=1)
    dist=d[np.arange(len(nn)),nn]
    initial=y[idx[nn]]
    after=np.where(fresh<dist[:,None],v[adapt],initial[:,None])
    signatures=np.column_stack([initial,after]).astype('uint8')
    distinct=len(np.unique(signatures,axis=0))
    changes=(after!=initial[:,None])
    out[cap]=dict(signatures=distinct,bits=(distinct-1).bit_length(),
        base_errors=int(sum(initial!=v[serve])),affected=int(changes.any(1).sum()),
        mean_revisions=float(changes.sum()/len(adapt)),mean_gain=float(((after==v[serve,None]).sum(axis=0)-(initial==v[serve]).sum()).mean()),
        mean_stale_mismatch=float(changes.mean()))
print(out)
(p/'family.json').write_text(json.dumps(out,indent=2)+'\n')
