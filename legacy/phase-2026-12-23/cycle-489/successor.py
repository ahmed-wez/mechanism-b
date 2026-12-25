"""A fixed 256-byte checkpoint. All data-dependent communication is in its payload."""
import json
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from joint import HERE,base,classes,den,group,h,y,freq,rank,one,power,mul

m=8
l=8
cols=[col for col in range(1,2**m) for _ in range(l)]
pivots=[(2**k-1)*l for k in range(m)]
kept=[i for i in range(len(cols)) if i not in pivots]
n=len(cols)+m
def encode(ids):
    targets=[int(h[i]) for i in ids]
    syndrome=0
    for b,col in zip(targets,cols):
        if b:syndrome^=col
    flip=None
    if syndrome:
        start=(syndrome-1)*l
        flip=min(range(start,start+l),key=lambda j:rank.index(classes[ids[j]]))
        targets[flip]^=1
    data=[targets[j] for j in kept]+targets[len(cols):]+[int(y[i]) for i in ids[len(cols):]]
    assert len(data)==n
    return np.packbits(data,bitorder='little').tobytes(),flip
def decode(payload):
    bits=np.unpackbits(np.frombuffer(payload,dtype=np.uint8),bitorder='little')
    state=np.zeros(n,dtype=np.uint8)
    state[kept]=bits[:len(kept)]
    syndrome=0
    for bit,col in zip(state,cols):
        if bit:syndrome^=col
    for k,j in enumerate(pivots):state[j]=(syndrome>>k)&1
    state[-m:]=bits[-2*m:-m]
    private=state.copy()
    private[-m:]=bits[-m:]
    return state,private

def certify():
    s=F(773,1024);u=F(207,256)
    base_reduced=power(base,l+m)
    changed=[x+(2**m-1)*y for x,y in zip(power(base,l),group(l,'repair'))]
    enhanced=[int(den*(1-u)),int(den*u)]
    coded=mul(changed,power(enhanced,m))
    denominator=2**m*den**(l+m)
    reduced_gaps=[F(sum(coded[t:])-2**m*sum(base_reduced[t:]),denominator) for t in range(1,l+m+1)]
    assert min(reduced_gaps)>0
    # Independent full-board convolution is unnecessary to prove positivity at every threshold.
    deviations=F(255,256)+m*F(1,8)*F(55,128)
    ratio=F(coded[-1],2**m*base_reduced[-1])
    return dict(n=n,bytes=n//8,reduced_tail_gains=list(map(str,reduced_gaps)),all_ratio=str(ratio),
                faithful_all=float(s**n),new_all=float(ratio*s**n),
                gain=float(sum(reduced_gaps)),departures=str(deviations))
if __name__=='__main__':
    res=certify()
    rng=np.random.default_rng(489)
    tests=[]
    for j in range(100):
        ids=rng.choice(16,n,p=freq/4096)
        payload,flip=encode(ids)
        if not j:
            (HERE/'checkpoint.bin').write_bytes(payload)
            payload=(HERE/'checkpoint.bin').read_bytes()
        main,secondary=decode(payload)
        intended=h[ids].copy()
        if flip is not None:intended[flip]^=1
        assert len(payload)==256 and np.array_equal(main,intended)
        assert np.array_equal(main[:-m],secondary[:-m]) and np.array_equal(secondary[-m:],y[ids[-m:]])
        tests.append(int(np.sum(main!=h[ids])))
    res['executed']=len(tests)
    (HERE/'results.json').write_text(json.dumps(res,indent=2))
    print({k:v for k,v in res.items() if k!='reduced_tail_gains'})
