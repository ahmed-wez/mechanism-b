"""python3 joint.py /path/to/full_archive /path/to/trials.json"""
import hashlib,itertools,json,sys
from math import comb
from functools import lru_cache
from pathlib import Path
import numpy as np
p=Path(__file__).parent
sys.path.insert(0,str(p.parent/'cycle-215'))
from records import records
rows=records(*sys.argv[1:])
bit=lambda x:int(hashlib.sha256(str(x).encode()).hexdigest(),16)%2
train=[r for r in rows if bit(r[0])==bit(r[2])==0]
test=[r for r in rows if bit(r[0])==bit(r[2])==1]
L=[3,4,7,8,11,12,15,16]; V=(-10,-5,5,10)
base=(None,)*8
def weights(ties):
    return [comb(7-j,ties-1)/comb(8,ties) if 7-j>=ties-1 else 0 for j in range(8)]
def priority(k):
    return sorted(range(4),key=lambda j:-sum(x or 0 for x in k[2*j:2*j+2]))
learn=np.mean([weights(sum(w[j]==max(w[n] for n in L) for j in L)) for _,_,w in train],axis=0)
theory=[sum((i/4)**j*((i+1)/4)**(7-j)/4 for i in range(4)) for j in range(8)]
def design(coef,limit=2):
    masses=np.array(coef).reshape(4,2).sum(1)
    policy={}
    @lru_cache(None)
    def opt(k):
        ranked=priority(k)
        best=sum(masses[r]*sum(x or 0 for x in k[2*j:2*j+2]) for r,j in enumerate(ranked))
        action=None
        if k.count(None)>8-limit:
            for i,v in enumerate(k):
                if v is not None:continue
                future=sum(opt(k[:i]+(x,)+k[i+1:]) for x in V)/4-1
                if future>best+1e-10:best,action=future,i
        policy[','.join('?' if x is None else str(x) for x in k)]=action
        return best
    gain=opt(base)
    return policy,gain
policy,gain=design(learn)
ideal,ideal_gain=design(theory)
packet=json.dumps(dict(weights=list(learn),policy=policy))
(p/'successor.json').write_text(packet+'\n')
loaded=json.loads(packet)['policy']
def terminal(order,w):
    best=max(w[j] for j in order)
    chosen=next(j for j in order if w[j]==best)
    work=order.index(chosen)+1 if best==10 else 8
    return chosen,work
def evaluate(w,pol):
    # Symmetrize the branch names, the two upstream roles and the two terminal roles.
    total=np.zeros(4);n=0
    for perm in itertools.permutations(range(4)):
        for flip in (0,1):
            k=list(base);q=0
            while True:
                a=pol.get(','.join('?' if x is None else str(x) for x in k))
                if a is None:break
                j=a//2;k[a]=w[1+4*perm[j]+((a%2)^flip)];q+=1
            for lf in (0,1):
                order=[3+4*perm[j]+(b^lf) for j in priority(k) for b in range(2)]
                leaf,work=terminal(order,w);j=(leaf-3)//4
                total+=[w[leaf],work,w[leaf]+w[1+4*j]+w[2+4*j],q];n+=1
    return total/n
@lru_cache(None)
def value(w,method):return evaluate(w,{'learned':loaded,'prior':ideal,'reset':{}}[method])
def summarize(rs,method):
    a=np.stack([value(w,method) for _,_,w in rs]).mean(0)
    return dict(private_net=a[0]-a[1],whole_gross=a[2],investigator_cost=a[3],whole_less_investigation=a[2]-a[3],owner_cost=a[1])
results={s:{m:summarize(rs,m) for m in ('learned','prior','reset')} for s,rs in [('train',train),('test',test)]}
# Alternative when the contributor already possesses the observed human measurements.
# Send a verified max only when it is present, ranking certified maxima by known upstream evidence.
def share(t,w):
    k=dict(t['reveals']);cert=[j for j in L if k.get(j)==10]
    if not cert:return value(w,'reset')[:3],False
    def upstream(j):
        b=(j-3)//4
        return k.get(1+4*b,0)+k.get(2+4*b,0)
    top=[j for j in cert if upstream(j)==max(map(upstream,cert))]
    return np.array([10,0,np.mean([10+w[1+4*((j-3)//4)]+w[2+4*((j-3)//4)] for j in top])]),True
values=[share(t,w) for _,t,w in test]
a=np.stack([v for v,_ in values]).mean(0)
results.update(learned_prior_net_gain=gain,exact_prior_net_gain=ideal_gain,exact_weights=theory,
   cert=dict(count=sum(f for _,f in values),trials=len(test),private_net=a[0]-a[1],whole=a[2],
    researcher_work=np.mean([len(t['reveals']) for _,t,_ in test]),owner_cost=a[1]))
(p/'results.json').write_text(json.dumps(results,indent=2)+'\n');print(results)
