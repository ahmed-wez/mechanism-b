"""Finite-state system identification and active synthesis of a specimen assay."""
from collections import defaultdict,Counter,deque
from functools import lru_cache
from itertools import product
from fractions import Fraction as F
from pathlib import Path
import json

def step(machine,state,x):
    entry=(machine>>(2*(2*state+x)))&3
    return entry//2,entry%2

def run(machine,word):
    state=0;output=[]
    for x in word:
        state,y=step(machine,state,x);output.append(y)
    return tuple(output)

def encode(fn):
    return sum((2*n+y)<<(2*(2*s+x)) for s,x in product(range(2),repeat=2)
               for n,y in [fn(s,x)])

ID=encode(lambda s,x:(0,x))
EDGE=encode(lambda s,x:(x,int(s==1 and x==0)))
RISING=encode(lambda s,x:(x,int(s==0 and x==1)))
WORDS=[w for l in range(1,5) for w in product(range(2),repeat=l)]
classes={}
for m in range(256):
    signature=tuple(run(m,w) for w in WORDS)
    classes.setdefault(signature,m)
MODELS=tuple(classes.values())
STATELESS=tuple(m for m in MODELS if all(run(m,w)==tuple(run(m,(x,))[0] for x in w) for w in WORDS))

def equivalent(m,n):
    states=[(0,0)];seen=set()
    while states:
        i,j=states.pop()
        if (i,j) in seen:continue
        seen.add((i,j))
        for x in (0,1):
            a,b=step(m,i,x);c,d=step(n,j,x)
            if b!=d:return False
            states.append((a,c))
    return True

@lru_cache(None)
def readings(m,w):return run(m,w)

def acquire(real,models=MODELS):
    remain=list(models);log=[]
    while len(remain)>1:
        def price(w):
            sizes=Counter(readings(m,w) for m in remain)
            gain=len(remain)**2-sum(n*n for n in sizes.values())
            return F(-gain,len(w)+1),len(w),w
        word=min(WORDS,key=price);o=run(real,word)
        remain=[m for m in remain if readings(m,word)==o]
        log.append(dict(inputs=word,outputs=o,candidates=len(remain),
                        stateless=sum(m in STATELESS for m in remain)))
        if not remain:break
    return remain,log

# State is (apparatus candidate, internal state, specimen bits). Words A and B
# set the input from an unknown specimen; the learner receives only the response.
def synth(models,target,budget,samples=2,allow_reset=True,transit=step):
    hidden=tuple((m,0,z) for m in models for z in range(2**samples))
    @lru_cache(None)
    def design(active,left):
        values={target[z] for _,_,z in active}
        if len(values)==1:return 0,('answer',values.pop())
        if left==0:return None,None
        best=(None,None)
        for a in range(2+samples+int(allow_reset)):
            groups=defaultdict(set)
            for m,s,z in active:
                if a==2+samples:new,y=0,2
                else:
                    x=a if a<2 else ((z>>(a-2))&1)
                    new,y=transit(m,s,x)
                groups[y].add((m,new,z))
            subs=[(y,design(tuple(sorted(g)),left-1)) for y,g in groups.items()]
            if any(v[0] is None for _,v in subs):continue
            depth=1+max(v[0] for _,v in subs)
            if best[0] is None or depth<best[0]:
                best=(depth,(a,{y:v[1] for y,v in subs}))
        return best
    return design(hidden,budget)

def execute(tree,real,z,samples,transit=step):
    state=0;n=0;ops=[]
    while tree[0]!='answer':
        a,branches=tree
        if a==2+samples:state,y=0,2
        else:
            x=a if a<2 else int(z>>(a-2))&1
            state,y=transit(real,state,x)
        tree=branches[str(y)] if str(y) in branches else branches[y]
        n+=1;ops.append(a)
    return tree[1],n,ops

def main():
    for m in range(256):
        assert equivalent(m,classes[tuple(run(m,w) for w in WORDS)])
    assert all(not equivalent(m,n) for i,m in enumerate(MODELS) for n in MODELS[:i])
    out={}
    for name,real in [('falling',EDGE),('rising',RISING)]:
        remain,log=acquire(real);assert equivalent(real,remain[0])
        record={'log':log,'model':remain[0],'reads':sum(len(t['inputs']) for t in log),'resets':len(log),'tasks':{}}
        for name2,target in [('A',(0,1,0,1)),('B',(0,0,1,1)),('both',(0,0,0,1)),('different',(0,1,1,0))]:
            depth,tree=synth(tuple(remain),target,5)
            loaded=json.loads(json.dumps(tree))
            trials=[execute(loaded,real,z,2) for z in range(4)]
            assert [v[0] for v in trials]==list(target)
            record['tasks'][name2]=dict(depth=depth,tree=tree,mean=sum(v[1] for v in trials)/4,trials=trials)
        out[name]=record
    out['classes']=len(MODELS);out['stateless']=len(STATELESS)
    Path('learning.json').write_text(json.dumps(out,indent=2))
    for name in ('falling','rising'):
        print(name,out[name]['log'],{k:(v['depth'],v['mean']) for k,v in out[name]['tasks'].items()})
    print('classes',len(MODELS))
if __name__=='__main__':main()
