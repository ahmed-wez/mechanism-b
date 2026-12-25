"""Invert a previous scientific encoder without using the installation's raw measurements."""
from functools import cache
from fractions import Fraction as F
from math import floor,ceil
from pathlib import Path
import struct,json,sys
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'cycle-467'
sys.path.insert(0,str(OLD))
from archive import decode,compact,exact_code

def candidate(c,k):
    return c if k is None else b'S'+c[1:]+struct.pack('b',k)

@cache
def box(blob):
    return tuple((ceil(v-5),floor(v+5)) for v in decode(blob,16)[1:-1])

def inside(x,b):
    return all(lo<=v<=hi for v,(lo,hi) in zip(x,b))

def encode(x):
    c=compact(x);base=exact_code(x);values=x[1:-1]
    if inside(values,box(c)) and len(c)<len(base):return c
    if len(base)>10:
        # Linear inequalities in the slope. Intersect them without assuming
        # monotonicity of the archive's maximum-error statistic.
        avg=F(sum(values),14);lo,hi=-128,127
        for i,v in enumerate(values,1):
            a,b=sorted((F(20)*(v-avg-5)/(2*i-15),F(20)*(v-avg+5)/(2*i-15)))
            lo=max(lo,ceil(a));hi=min(hi,floor(b))
        if lo<=hi:return candidate(c,lo)
    return base

def possible(blob,test,want):
    return feasible(blob,[test] if want else [],[] if want else [test])

def feasible(blob,accepted,rejected):
    c=b'C'+blob[1:9];first,last,total=struct.unpack('>hhi',blob[1:9])
    accept=[box(blob)];reject=[]
    if blob[:1]==b'S':
        k=int.from_bytes(blob[-1:],signed=True);reject.append(box(c))
        if k>-128:reject.append(box(candidate(c,k-1)))
    accept.extend(map(box,accepted));reject.extend(map(box,rejected))
    lo=[max(a[i][0] for a in accept) for i in range(14)]
    hi=[min(a[i][1] for a in accept) for i in range(14)]
    target=total-first-last-sum(lo)
    if any(a>b for a,b in zip(lo,hi)) or not 0<=target<=sum(hi)-sum(lo):return None
    # For each set of failed-box flags, a bitset of feasible partial sums.
    layers=[{0:1}];moves=[]
    for i,(a,b) in enumerate(zip(lo,hi)):
        opts=[(v-a,sum(1<<j for j,r in enumerate(reject) if not r[i][0]<=v<=r[i][1])) for v in range(a,b+1)]
        nxt={}
        for mask,sums in layers[-1].items():
            for delta,bad in opts:
                key=mask|bad
                nxt[key]=nxt.get(key,0)|(sums<<delta)
        moves.append(opts);layers.append(nxt)
    mask=(1<<len(reject))-1
    if not (layers[-1].get(mask,0)>>target)&1:return None
    # Seek an actual old-encoder preimage; a witness checked byte-for-byte
    # closes the only relaxation (competition from lossless encodings).
    def recover(i,flags,gap,rev):
        if i<0:
            x=[first,*reversed(rev),last]
            return x if encode(x)==blob else None
        options=moves[i][::1 if i%2 else -1]
        for delta,bad in options:
            if delta>gap:continue
            for prev,sums in layers[i].items():
                if prev|bad!=flags or not ((sums>>(gap-delta))&1):continue
                found=recover(i-1,prev,gap-delta,rev+[lo[i]+delta])
                if found is not None:return found
        return None
    return recover(13,mask,target,[])

def records():
    with (OLD/'faithful.bin').open('rb') as f:
        for day in json.loads((OLD/'index.json').read_text())['starts']:
            yield day,f.read(f.read(1)[0])
        assert not f.read(1)

def main():
    summary=[];cases={}
    for day,blob in records():
        if blob[:1] not in (b'C',b'S'):continue
        c=b'C'+blob[1:9];yes=no=amb=0;examples=[]
        for k in [None,*range(-128,128)]:
            test=candidate(c,k)
            a=possible(blob,test,True);b=possible(blob,test,False)
            assert a is not None or b is not None
            if a is not None and b is not None:
                amb+=1
                if len(examples)<1:examples.append(dict(k=k,safe=a,unsafe=b))
            elif a is not None:yes+=1
            else:no+=1
        cases[day]=examples
        summary.append(dict(day=day,tag=chr(blob[0]),certain_safe=yes,certain_unsafe=no,ambiguous=amb))
    (ROOT/'identified.json').write_text(json.dumps(summary,indent=1))
    (ROOT/'witnesses.json').write_text(json.dumps(cases,indent=1))
    print(summary)
if __name__=='__main__':main()
