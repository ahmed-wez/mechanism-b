"""Jointly encode a raw classifier decision and a mandate-specific residual."""
from pathlib import Path
import json, sys, zipfile
import numpy as np
from sklearn.cluster import KMeans
p=Path(__file__).parent
with zipfile.ZipFile(sys.argv[1]) as z:
    a,b=[np.loadtxt(z.open('optdigits.'+s),delimiter=',') for s in ('tra','tes')]
a=a[np.random.default_rng(206).permutation(len(a))]
mu=np.stack([(a[:1200,:64][a[:1200,64]==i]>=8).mean(axis=0) for i in range(10)])
def parts(rows):
    x=rows[:,:64]>=8
    return np.stack([((x-m)**2).sum(1) for m in mu],1).argmin(1), x.reshape(-1,8,8)[:,:,4:].reshape(-1,32)
dg,u=parts(a[2000:])
dt,v=parts(b)
def fit(group,n):
    km=KMeans(n_clusters=n,random_state=206,n_init=1,max_iter=40).fit(group)
    return km.cluster_centers_>=.5
book=np.stack([fit(u[dg==i],16) for i in range(10)])
records=np.array([16*g+np.count_nonzero(book[g]!=row,axis=1).argmin() for g,row in zip(dt,v)],'uint8')
(p/'dictionary.bin').write_bytes(np.packbits(book).tobytes()+records.tobytes())
# Replay persisted image. All stored values directly index the 160 templates.
blob=(p/'dictionary.bin').read_bytes()
table=np.unpackbits(np.frombuffer(blob[:640],'uint8')).reshape(160,32)
indices=np.frombuffer(blob[640:],'uint8')
assert np.array_equal(indices//16,dt)
checks=dict(images=len(indices),table_bytes=640,service_bytes=len(blob),right=float((table[indices]==v).mean()),identity=float((indices//16==b[:,64]).mean()))
print(checks)
(p/'dictionary.json').write_text(json.dumps(checks,indent=2)+'\n')
# Equal-sized unrestricted dictionary with supervised private readout.
# The readout gets the same 160-entry map for both architectures (implicit in hybrid).
generic=fit(u,160)
def index(samples,table):
    return np.array([np.count_nonzero(table!=row,axis=1).argmin() for row in samples],dtype='uint8')
train_idx=index(u,generic)
test_idx=index(v,generic)
labels=a[2000:,64].astype(int)
mode=np.array([np.bincount(labels[train_idx==i],minlength=10).argmax() for i in range(160)],dtype='uint8')
def serial(table,lookup,idx):
    return np.packbits(table).tobytes()+((lookup[::2]<<4)|lookup[1::2]).tobytes()+idx.tobytes()
def replay(blob):
    t=np.unpackbits(np.frombuffer(blob[:640],'uint8')).reshape(160,32)
    lu=np.frombuffer(blob[640:720],'uint8')
    lab=np.stack([lu>>4,lu%16],axis=1).ravel()
    ix=np.frombuffer(blob[720:],'uint8')
    return dict(size=len(blob),right=float((t[ix]==v).mean()),identity=float((lab[ix]==b[:,64]).mean()))
for name,blob in [('conditional',serial(book,np.arange(160,dtype='uint8')//16,records)),('generic',serial(generic,mode,test_idx))]:
    (p/(name+'.bin')).write_bytes(blob)
    checks[name]=replay((p/(name+'.bin')).read_bytes())
print(checks)
(p/'dictionary.json').write_text(json.dumps(checks,indent=2)+'\n')
