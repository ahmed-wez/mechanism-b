"""python3 organism.py /path/to/UCI-optdigits.zip"""
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
import numpy as np

def load(name):
    with zipfile.ZipFile(sys.argv[1]) as z:
        return np.loadtxt(io.BytesIO(z.read(name)), delimiter=',',dtype=int)
def cells(tree):
    return [tuple(r) for r in tree]
def moves(tree):
    for i,(a,b,c,d) in enumerate(tree):
        for k in range(a+1,b):
            yield tree[:i]+[(a,k,c,d),(k,b,c,d)]+tree[i+1:]
        for k in range(c+1,d):
            yield tree[:i]+[(a,b,c,k),(a,b,k,d)]+tree[i+1:]
def encode(x,tree):
    bits=np.stack([2*x[:,a:b,c:d].sum((1,2)) >= (b-a)*(d-c) for a,b,c,d in tree],axis=1)
    return bits
def decode(bits,tree):
    out=np.zeros((len(bits),8,8),dtype=bool)
    for j,(a,b,c,d) in enumerate(tree):
        out[:,a:b,c:d]=bits[:,j,None,None]
    return out
def predict(x):
    # Equivalent to nearest centroid for binary or continuous vector inputs.
    return (2*x.reshape(-1,64)@centres.T-(centres**2).sum(1)).argmax(1)
def metrics(x,y,tree):
    rec=decode(encode(x,tree),tree)
    return dict(private=float((predict(rec)==y).mean()),left=float((rec[:,:,:4]==x[:,:,:4]).mean()),right=float((rec[:,:,4:]==x[:,:,4:]).mean()))
def grow(x,y,tree,goal,limit):
    trace=[]
    while len(tree)<limit:
        proposals=list(moves(tree))
        ms=[metrics(x,y,t) for t in proposals]
        j=max(range(len(ms)),key=lambda i:ms[i][goal])
        tree=proposals[j]
        trace.append(dict(candidates=len(ms),outcome=ms[j]))
    return tree,trace

tr,te=load('optdigits.tra'),load('optdigits.tes')
rng=np.random.default_rng(206)
tr=tr[rng.permutation(len(tr))]
def xy(r):
    return r[:,:64].reshape(-1,8,8)>=8,r[:,64]
x,y=xy(tr)
centres=np.stack([x[:1200][y[:1200]==i].mean(0).ravel() for i in range(10)])
tx,ty=xy(te)
root=[(0,8,0,8)]
parent,pt=grow(x[1200:2000],y[1200:2000],root,'left',4)
# Constructors instantiate from a serialized common parent.
packet=json.dumps(dict(tree=parent,rule='follow mandate'))
records={}
for name,goal,fresh in [('internal','right',False),('external','right',False),('private','private',False),('stale','left',False),('reset','right',True),('reset_private','private',True)]:
    child=root if fresh else cells(json.loads(packet)['tree'])
    tree,trace=grow(x[2000:],y[2000:],child,goal,8)
    records[name]=dict(tree=tree,trace=trace,audit=metrics(tx,ty,tree),training=metrics(x[2000:],y[2000:],tree))
# Test a repertoire of private readouts that depends only on the same raw inferred digit.
raw=predict(tx)
goal_tests={}
for key,t in [('parity',np.arange(10)%2),('high',np.arange(10)>=5),('identity',np.arange(10))]:
    goal_tests[key]=float((t[raw]==t[ty]).mean())
# Physically pack an addressable 8-bit base record plus its four-bit cached inference.
tree=cells(records['internal']['tree'])
bits=encode(tx,tree)
base=np.packbits(bits,axis=1).ravel().tobytes()
nibbles=np.pad(raw.astype('uint8'),(0,len(raw)%2))
cache=((nibbles[::2]<<4)|nibbles[1::2]).tobytes()
p=Path(__file__).parent
(p/'hybrid.bin').write_bytes(base+cache)
result=dict(source_sha256=hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest(),parent=parent,parent_trace=pt,parent_audit=metrics(tx,ty,parent),records=records,cached=goal_tests,base_bytes=len(base),cache_bytes=len(cache),images=len(raw),full_binary_copy_bytes=8*len(raw))
(p/'results.json').write_text(json.dumps(result,indent=2)+'\n')
print({k:(v['audit'],sum(t['candidates'] for t in v['trace'])) for k,v in records.items()},goal_tests,len(base),len(cache),result['parent_audit'])
