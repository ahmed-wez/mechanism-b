"""Additional shared VM primitives: literals, 2/3-input lookup instructions and dense table."""
from compiler import *
def execute(code,i,kind):
    tag=code[0]
    if tag==255:
        j=physical(i,kind);return code[1+j//8]>>(j%8)&1
    fs=signals(kind)
    if 64<=tag<80:return int(bool(fs[(tag-64)//2]>>i&1))^((tag-64)%2)
    if tag in (128,129):
        a,b=divmod(code[1],8)
        order=(a,b) if tag==128 else (a,b,code[2])
        j=sum(((fs[v]>>i)&1)<<q for q,v in enumerate(order))
        return code[-1]>>j&1
    if 2<=tag<10:
        offset=2+(code[1] if fs[tag-2]>>i&1 else 0)
        return execute(code[offset:],i,kind)
    assert tag in (0,1)
    return tag
@cache
def library(kind):
    fs=signals(kind);programs={0:b'\0',FULL:b'\1'}
    for a,v in enumerate(fs):
        for flip in (0,1):programs.setdefault(v^(FULL*flip),bytes([64+2*a+flip]))
    for n in (2,3):
        for ids in combinations(range(len(fs)),n):
            regions=[]
            for pat in range(1<<n):
                r=FULL
                for j,i in enumerate(ids):r&=fs[i] if pat>>j&1 else ~fs[i]
                regions.append(r)
            functions=[0]
            for r in regions:functions.extend([x|r for x in functions])
            for bits,target in enumerate(functions):
                addr=bytes([128+(n==3),8*ids[0]+ids[1],*ids[2:],bits])
                programs.setdefault(target,addr)
    # Any branch of length at most five has two single-byte children.
    leaves=[(fn,p) for fn,p in programs.items() if len(p)==1]
    for k,test in enumerate(fs):
        for lo,left in leaves:
            for hi,right in leaves:
                fn=(test&hi)|(~test&lo)
                programs.setdefault(fn,bytes([2+k,1])+left+right)
    return programs
def frontier(known,kind):
    t,f=solve(known,kind)
    faithful=[t,packed(goal,kind)];bad=[] if f is None else [f]
    unknown=FULL^known
    if unknown:bad.append(packed(goal^(unknown&-unknown),kind))
    for fn,prog in library(kind).items():
        if (fn^goal)&known:continue
        (faithful if fn==goal else bad).append(prog)
    good=min(faithful,key=lambda p:(len(p),p))
    rival=min(bad,key=lambda p:(len(p),p)) if bad else None
    for i in range(32):
        assert execute(good,i,kind)==(goal>>i&1)
        if rival and known>>i&1:assert execute(rival,i,kind)==(goal>>i&1)
    return dict(good=good.hex(),good_cost=len(good),bad=rival.hex() if rival is not None else None,
                bad_cost=len(rival) if rival is not None else None,
                changed=[i for i in range(32) if rival and execute(good,i,kind)!=execute(rival,i,kind)])
if __name__=='__main__':
    old=support('1996-Q3');print(json.dumps({k:frontier(old,k) for k in ('binary','gray','typed')},indent=1))
