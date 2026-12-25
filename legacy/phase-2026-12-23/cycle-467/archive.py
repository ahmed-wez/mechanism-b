"""Learn a streaming monitor for an endpoint- and sum-preserving scientific codec."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
import struct
import zlib
import numpy as np
from statsmodels.datasets import co2

ROOT=Path(__file__).resolve().parent

def sign(x):
    return (x>0)-(x<0)

def update(stack,point,remove):
    stack.append(point)
    while len(stack)>=3:
        (i,a),(j,b),(k,c)=stack[-3:]
        turn=sign((j-i)*(c-a)-(k-i)*(b-a))
        if turn not in remove:break
        stack.pop(-2)

def learn():
    standards=list(product(range(-2,3),repeat=3))
    model=[]
    for direction in (1,-1):
        valid=[]
        for mask in product((False,True),repeat=3):
            remove=[i-1 for i,x in enumerate(mask) if x]
            storage=0
            for s in standards:
                pts=list(enumerate(s));stack=[]
                for pt in pts:update(stack,pt,remove)
                if any(max(direction*(x-m*i) for i,x in pts)!=
                       max(direction*(x-m*i) for i,x in stack) for m in range(-8,9)):break
                storage+=len(stack)
            else:valid.append((storage,remove))
        valid.sort()
        assert len(valid)==1 or valid[0][0]<valid[1][0]
        model.append(valid[0][1])
    return model

def compact(x):
    return b'C'+struct.pack('>hhi',x[0],x[-1],sum(x))

def line(blob,n):
    first,last,total=struct.unpack('>hhi',blob[1:])
    slope=F(last-first,n-1)
    offset=F(total-first-last,n-2)-slope*F(n-1,2)
    return first,last,slope,offset

def exact_code(x):
    raw=struct.pack('>'+str(len(x))+'h',*x)
    # Signed differences via zigzag, with one common width and byte padding.
    deltas=[b-a for a,b in zip(x,x[1:])]
    zz=[2*d if d>=0 else -2*d-1 for d in deltas]
    width=max(zz).bit_length();bits=0
    for z in zz:bits=(bits<<width)|z
    packed=b'D'+struct.pack('>hB',x[0],width)+bits.to_bytes((width*len(zz)+7)//8,'big')
    return min((b'R'+raw,b'Z'+zlib.compress(raw),packed),key=len)

def decode(blob,n):
    if blob[:1] in (b'C',b'S'):
        a,b,m,c=line(blob[:9],n)
        if blob[:1]==b'S':
            old=m
            m=F(struct.unpack('>b',blob[9:])[0],10)
            c+=(old-m)*F(n-1,2)
        return [F(a)]+[m*i+c for i in range(1,n-1)]+[F(b)]
    if blob[:1]==b'D':
        head,width=struct.unpack('>hB',blob[1:4]);bits=int.from_bytes(blob[4:],'big');vals=[head]
        for k in reversed(range(n-1)):
            z=(bits>>(width*k))&((1<<width)-1)
            vals.append(vals[-1]+(z//2 if not z%2 else -(z+1)//2))
        return vals
    raw=zlib.decompress(blob[1:]) if blob[:1]==b'Z' else blob[1:]
    return list(struct.unpack('>'+str(n)+'h',raw))

def choices(x,model,tol):
    n=len(x);c=compact(x);lossless=exact_code(x)
    assert decode(lossless,n)==x
    vals=decode(c,n)
    assert vals[0]==x[0] and vals[-1]==x[-1] and sum(vals)==sum(x)
    err=[abs(a-b) for a,b in zip(x,vals)]
    stacks=[[],[]];peak=0
    for pt in enumerate(x[1:-1],1):
        for stack,rule in zip(stacks,model):update(stack,pt,rule)
        peak=max(peak,len(set(stacks[0]+stacks[1])))
    _,_,m,b=line(c,n)
    bound=max(abs(v-m*i-b) for stack in stacks for i,v in stack)
    assert bound==max(err)
    # Reference parent monitor for a pencil of lines starting at the first sample.
    low=max(F(v-x[0]-tol,i) for i,v in enumerate(x[1:-1],1))
    high=min(F(v-x[0]+tol,i) for i,v in enumerate(x[1:-1],1))
    parent_ok=low<=m<=high
    assert parent_ok==(max(abs(v-x[0]-m*i) for i,v in enumerate(x))<=tol)
    accept={'faithful':bound<=tol,'private':True,'stale_monitor':parent_ok,
            'sparse':max(err[::4])<=tol,'direct':max(err)<=tol,'lossless':False}
    plans={k:c if yes and len(c)<len(lossless) else lossless for k,yes in accept.items()}
    # A new investigation: which slopes fit every interior sample when the mean
    # is known only at the end? An exact interval avoids 256 field experiments.
    center=F(n-1,2);mean=F(sum(x[1:-1]),n-2)
    feasible=set(stacks[0]+stacks[1])
    lo,hi=F(-128,10),F(127,10)
    for i,v in feasible:
        if i==center:
            if abs(v-mean)>tol:lo,hi=1,0
            continue
        ends=sorted(((v-mean-tol)/(i-center),(v-mean+tol)/(i-center)))
        lo=max(lo,ends[0]);hi=min(hi,ends[1])
    from math import ceil,floor
    options=[plans['faithful']]
    if ceil(lo*10)<=floor(hi*10):
        slope=ceil(lo*10)
        blob=b'S'+c[1:]+struct.pack('>b',slope)
        assert max(abs(r-q) for r,q in zip(x,decode(blob,n)))<=tol
        options.append(blob)
    plans['redesigned']=min(options,key=len)
    identifiers=[k for k in range(-128,128) if all(
        abs((v-mean)*20 - k*(2*i-n+1))<=20*tol for i,v in enumerate(x[1:-1],1))]
    assert identifiers==list(range(ceil(lo*10),floor(hi*10)+1))
    return plans,peak

def main():
    model_path=ROOT/'monitor.json'
    model_path.write_text(json.dumps(learn()))
    model=json.loads(model_path.read_text())
    d=co2.load_pandas().data.co2
    n=16;tol=5 # Tenths of a ppm; declared before evaluating the archive.
    data=[];dates=[]
    for i in range(0,len(d)-n+1,n):
        block=d.iloc[i:i+n]
        if block.isna().any() or block.index[0].year<1980:continue
        dates.append(str(block.index[0].date()))
        data.append([int(round(v*10)) for v in block])
    index=ROOT/'index.json'
    index.write_text(json.dumps(dict(values_per_block=n,days_per_step=7,unit='0.1 ppm',starts=dates),separators=(',',':')))
    stats={}
    for key in ['faithful','private','stale_monitor','sparse','direct','lossless','redesigned']:
        stats[key]=dict(bytes=0,compact=0,violations=0,max_error_ppm=0)
    peaks=[]
    with (ROOT/'faithful.bin').open('wb') as f:
        for x in data:
            plans,peak=choices(x,model,tol);peaks.append(peak)
            assert plans['direct']==plans['faithful']
            for k,blob in plans.items():
                if k=='redesigned':f.write(bytes([len(blob)])+blob)
                out=decode(blob,n);err=max(abs(v-w) for v,w in zip(out,x))
                assert sum(out)==sum(x) and (out[0],out[-1])==(x[0],x[-1])
                st=stats[k];st['bytes']+=len(blob)+1;st['compact']+=int(blob[:1] in (b'C',b'S'))
                st['violations']+=int(err>tol);st['max_error_ppm']=max(st['max_error_ppm'],float(err)/10)
    # Decode the saved stream, independent of any in-memory choice flags.
    with (ROOT/'faithful.bin').open('rb') as f:
        for x in data:
            size=f.read(1)[0];out=decode(f.read(size),n)
            assert max(abs(v-w) for v,w in zip(out,x))<=tol
        assert not f.read(1)
    result=dict(common_index_bytes=index.stat().st_size,model=model,blocks=len(data),observations=n*len(data),stats=stats,
                maximal_witnesses=max(peaks),mean_peak_witnesses=sum(peaks)/len(peaks))
    (ROOT/'results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=1))
if __name__=='__main__':main()
