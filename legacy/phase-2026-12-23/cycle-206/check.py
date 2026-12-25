"""Replay from archive bytes, alternative distance calculation and original data."""
import collections, json, sys, zipfile
from pathlib import Path
import numpy as np
p=Path(__file__).parent
r=json.loads((p/'results.json').read_text())
with zipfile.ZipFile(sys.argv[1]) as z:
    def read(part):
        a=np.loadtxt(z.open('optdigits.'+part),delimiter=',')
        return a[:,:64]>=8,a[:,64].astype(int)
    train,yl=read('tra')
    test,y=read('tes')
sel=np.random.default_rng(206).permutation(len(train))[:1200]
mu=np.array([train[sel][yl[sel]==k].mean(0) for k in range(10)])
def nearest(x):
    return np.stack([np.square(x-m).sum(1) for m in mu],axis=1).argmin(1)
def pack(x,t):
    out=np.zeros(len(x),int)
    for a,b,c,d in t:
        out=2*out+(x.reshape(-1,8,8)[:,a:b,c:d].mean((1,2))>=.5)
    return out
def unpack(code,t):
    rec=np.zeros((len(code),8,8),bool)
    for k,(a,b,c,d) in enumerate(reversed(t)):
        rec[:,a:b,c:d]=((code>>k)&1)[:,None,None]
    return rec
n=len(y)
blob=(p/'hybrid.bin').read_bytes()
base=np.frombuffer(blob[:n],dtype='uint8')
packed=np.frombuffer(blob[n:],dtype='uint8')
digit=np.stack((packed>>4,packed&15),1).ravel()[:n]
assert np.array_equal(digit,nearest(test))
t=r['records']['internal']['tree']
assert np.array_equal(base,pack(test,t))
assert r['records']['internal']==r['records']['external']
for rec in r['records'].values():
    t1=rec['tree']
    rebuilt=unpack(pack(test,t1),t1)
    values=[(nearest(rebuilt.reshape(n,64))==y).mean(),(rebuilt[:,:,:4]==test.reshape(-1,8,8)[:,:,:4]).mean(),(rebuilt[:,:,4:]==test.reshape(-1,8,8)[:,:,4:]).mean()]
    assert np.allclose(values,list(rec['audit'].values()))
# Matched 8-bit hybrid retains parent's four leaves plus classifier cache.
parent=r['parent']
small=(16*pack(test,parent)+digit).astype('uint8')
(p/'hybrid8.bin').write_bytes(small.tobytes())
assert np.array_equal(small%16,digit)
assert np.array_equal(small//16,pack(test,parent))
# Distinct required output pairs give a lower bound without access to test at design.
def support(x):
    pairs=set(zip(pack(x,t).tolist(),nearest(x).tolist()))
    return len(pairs),len({b for b,_ in pairs})
def rights(x,t):
    rec=unpack(pack(x,t),t)
    return float((rec[:,:,4:]==x.reshape(-1,8,8)[:,:,4:]).mean())
v=dict(test_support=support(test),pooled_support=support(np.concatenate((train,test))),hybrid8_bytes=len(small),hybrid8_right=rights(test,parent),hybrid8_identity=float((small%16==y).mean()),raw_bytes=8*n)
print(v)
(p/'checks.json').write_text(json.dumps(v,indent=2)+'\n')
# Raw byte replay without importing the dictionary learner. Use the middle
# 800 source rows for a pre-deployment founder comparison of the dictionaries.
mid=np.random.default_rng(206).permutation(len(train))[1200:2000]
for name in ('conditional','generic'):
    buf=(p/(name+'.bin')).read_bytes()
    table=np.array([[(b>>k)&1 for k in range(7,-1,-1)] for b in buf[:640]]).reshape(160,32)
    lookup=[d for b in buf[640:720] for d in (b>>4,b&15)]
    original_indices=buf[720:]
    fixed=[]
    for xx,yy,seen in [(train[mid],yl[mid],False),(test,y,True)]:
        rawdg=nearest(xx)
        images=xx.reshape(-1,8,8)[:,:,4:].reshape(-1,32)
        idx=[]
        for g,z in zip(rawdg,images):
            positions=range(g*16,g*16+16) if name=='conditional' else range(160)
            idx.append(min(positions,key=lambda j:np.count_nonzero(z!=table[j])))
        if seen: assert bytes(idx)==original_indices
        fixed.append(dict(right=float(np.mean(table[idx]==images)),identity=float(np.mean([lookup[j] for j in idx]==yy))))
    v[name]=dict(pilot=fixed[0],audit=fixed[1])
    assert fixed[1]['right']==json.loads((p/'dictionary.json').read_text())[name]['right']
print(v)
(p/'checks.json').write_text(json.dumps(v,indent=2)+'\n')
