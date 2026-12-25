"""Acquire a correction for an unannounced reversal of the second mixing input."""
from directions import *
world=tuple(product(range(2),range(len(states))))
N=len(world);full=(1<<N)-1
def line(cmd,mode):
    a,i,j,s,o=cmd
    v=ports[i] if a=='single' else combine(ports,i,j,s*(-1 if mode else 1))
    return tuple(o*x for x in v)
commands=[('single',i,0,0,o) for i,o in product(range(4),(-1,1))]
commands += [('mix',i,j,s,o) for (i,j,s),o in product(raw,(-1,1))]
def mask(f):return sum(1<<i for i,(m,k) in enumerate(world) if f(m,k))
splits={}
for cmd in commands:
    v=mask(lambda m,k:dot(states[k],line(cmd,m))>0)
    splits.setdefault(v,cmd)
# Actually search for a diagnostic on a known signed unit reference.
reference=None
for cmd,load in product(commands,((1,0),(0,1))):
    resp=[int(dot(line(cmd,m),load)>0) for m in (0,1)]
    if resp[0]!=resp[1]:
        reference=(cmd,load,resp);break
refmask=mask(lambda m,k:reference[2][m])
labels=tuple(mask(lambda m,k:k==i) for i in range(33))
@cache
def plan(ids,left,permit):
    ng=sum(bool(mask&ids) for mask in labels)
    if ng==1:return 0,('predict',next(i for i,g in enumerate(labels) if ids&g))
    if ng>2**left or left==0:return 999999,None
    options=dict(splits)
    if permit:options[refmask]='standard'
    best=(999999,None);used=set()
    for m,op in options.items():
        r=ids&m;l=ids^r
        if not l or not r or (r,l) in used or (l,r) in used:continue
        used.add((r,l))
        a,A=plan(l,left-1,permit)
        if A is None:continue
        b,B=plan(r,left-1,permit)
        if B is not None and ids.bit_count()+a+b<best[0]:
            best=(ids.bit_count()+a+b,(op,A,B))
    return best
def tree(ids,permit):
    for d in range(6,12):
        k,t=plan(ids,d,permit)
        if t is not None:return d,k,t
    return None,None,None
def execute_plan(t,m,w,ids):
    ops=0;refs=0
    while t[0]!='predict':
        op=t[0]
        if op=='standard':
            bit=reference[2][m];a=refmask;refs+=1
        else:
            bit=read(states[w],line(op,m),'guard')>0
            a=mask(lambda h,k:dot(states[k],line(op,h))>0)
        ids=ids&a if bit else ids&~a;t=t[1+int(bit)];ops+=1
    assert t[1]==w
    return ops,refs,ids
if __name__=='__main__':
    initial=json.load(open('methods.json'))['packet']['tree']
    equivalent={v:next(c for c in commands if line(c,0)==v) for v in tuple(directions)+tuple(negative(v) for v in directions)}
    faulty=0
    for k,w in enumerate(states):
        t=initial
        while t[0]=='probe':
            bit=read(w,line(equivalent[tuple(t[1])],1),'guard')>0;t=t[1+int(bit)]
        faulty+=sum(a!=b for a,b in zip(truth[t[1]],truth[k]))
    result={'diagnostic':reference,'raw_mistakes':faulty,'out_of':396}
    for permit in (False,True):
        d,total,t=tree(full,permit)
        if t is None:
            result[str(permit)]=None;continue
        tf=json.loads(json.dumps(t));first=second=refs=known=0
        banks=[mask(lambda a,i:a==m) for m in (0,1)]
        candidates={i:tree(i,permit)[2] for i in (*banks,full)}
        for m,k in world:
            n,ref,post=execute_plan(tf,m,k,full)
            compatible=[a for a in (0,1) if post&banks[a]]
            inherited=sum(banks[a] for a in compatible)
            known+=int(len(compatible)==1)
            first+=n;refs+=ref
            for h in range(33):
                n,_,_=execute_plan(candidates[inherited],m,h,inherited);second+=n
        result[str(permit)]=dict(worst=d,mean=str(F(first,N)),next_mean=str(F(second,N*33)),resolved=str(F(known,N)),reference_reads=str(F(refs,N)))
    print(json.dumps(result,indent=1))
