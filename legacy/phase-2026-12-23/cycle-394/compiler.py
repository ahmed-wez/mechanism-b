"""Search all decision trees over a finite interface, retaining a cheapest nonfaithful executable."""
from functools import cache
from itertools import combinations
from pathlib import Path
import json,sys
source=Path(__file__).resolve().parent.parent/'cycle-393'
events=json.loads((source/'events.json').read_text())
catalog=json.loads((source/'instrument.json').read_text())
@cache
def binvalue(i):
    names=[catalog['features'][str(c)] for c in catalog['items'][str(i)] if 161<=c<=170]
    assert len(names)==1
    return ['below $15','$15-$30','$30-$50','over $50'].index(names[0])
FULL=(1<<32)-1
def encode(m,a,b):return 16*m+4*a+b
def mask(f):return sum(1<<i for i in range(32) if f(i))
goal=mask(lambda i:i//16 and (i%4)<((i//4)%4))
def support(quarter):
    return sum(1<<i for i in {encode(c=='M',binvalue(a),binvalue(b)) for q,a,c,b,n in events if q==quarter and c in ('M','S')})
def physical(i,kind):
    a,b=i//4%4,i%4
    return encode(i//16,a^(a>>1),b^(b>>1)) if kind=='gray' else i

def packed(target,kind):
    raw=sum(1<<physical(i,kind) for i in range(32) if target>>i&1)
    return bytes([255])+raw.to_bytes(4,'little')

@cache
def signals(kind):
    bits=[mask(lambda i:(physical(i,kind)>>k)&1) for k in range(5)]
    if kind=='typed':
        bits.extend([mask(f) for f in [lambda i:i%4<i//4%4,lambda i:i%4>i//4%4,lambda i:i%4==i//4%4]])
    return bits
def vm(code,i,kind):
    if code[0]==255:
        j=physical(i,kind)
        return (code[1+j//8]>>(j%8))&1
    feats=signals(kind);pc=0
    while code[pc]>=2:
        feature=code[pc]-2
        pc+=2+(code[pc+1] if feats[feature]&(1<<i) else 0)
    return code[pc]
def solve(known,kind):
    fs=signals(kind)
    @cache
    def visit(g):
        # Best program for faithful and nonfaithful behavior on this subdomain.
        best=[None,None]
        def add(fault,code):
            j=int(fault)
            if best[j] is None or (len(code),code)<(len(best[j]),best[j]):best[j]=code
        for bit in (0,1):
            mismatch=g&(goal if bit==0 else ~goal)
            if not mismatch&known:add(bool(mismatch),bytes([bit]))
        for k,f in enumerate(fs):
            left=g&~f;right=g&f
            if not left or not right:continue
            for a,x in enumerate(visit(left)):
                if x is None:continue
                for b,y in enumerate(visit(right)):
                    if y is not None:add(a or b,bytes([2+k,len(x)])+x+y)
        return best
    return visit(FULL)
def output(code,kind):return mask(lambda i:vm(code,i,kind))
def minimal_teaching(known,kind):
    candidates=[i for i in range(32) if not (known>>i)&1]
    subsets=[sum(1<<i for i in s) for j in range(len(candidates)+1) for s in combinations(candidates,j)]
    witnesses=[];attempts=0
    for extra in subsets:
        if any(not w&extra for w in witnesses):continue
        good,bad=solve(known|extra,kind);attempts+=1
        if bad is None or len(bad)>len(good):
            return dict(extra=[i for i in candidates if extra>>i&1],attempts=attempts,
                        witnesses=[hex(w) for w in witnesses],cost=len(good),rival=len(bad) if bad else None)
        wrong=goal^output(bad,kind);assert wrong and not wrong&(known|extra)
        witnesses.append(wrong)
def baseline(known,kind):
    a,b=solve(known,kind)
    lookup=packed(goal,kind)
    fault=(~known&FULL)&-(~known&FULL)
    alternative=packed(goal^fault,kind)
    assert output(lookup,kind)==goal and output(alternative,kind)==goal^fault
    return dict(good=len(a),bad=len(b) if b else None,good_program=a.hex(),bad_program=b.hex() if b else None,
                cheapest_joint_good=min(len(a),5),cheapest_joint_bad=min(len(b),5) if b else 5)
if __name__=='__main__':
    known=support('1996-Q3')
    print(json.dumps(dict(cases=known.bit_count(),known=hex(known),goal=hex(goal),
        regimes={k:dict(initial=baseline(known,k),certificate=minimal_teaching(known,k)) for k in ('binary','gray','typed')}),indent=1))
