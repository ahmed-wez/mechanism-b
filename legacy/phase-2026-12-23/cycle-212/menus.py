"""python3 menus.py /path/to/sushi3-2016.zip. Saves only aggregates."""
import hashlib,itertools,json,math,sys,zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
p=Path(__file__).parent
src=Path(sys.argv[1])
with zipfile.ZipFile(src) as z:
    def read(k):
        return [tuple(map(int,line.split()[2:])) for line in z.read('sushi3-2016/sushi3'+k+'.5000.10.order').splitlines()[1:]]
    A,B=read('a'),read('b')
    price={int(l.split(b'\t')[0]):float(l.split(b'\t')[7]) for l in z.read('sushi3-2016/sushi3.idata').splitlines()}
assert len(A)==len(B)==5000
pairs=[(tuple(x for x in a if x in b),tuple(x for x in b if x in a)) for a,b in zip(A,B)]
perm=np.random.default_rng(212).permutation(len(pairs))
train,test=perm[:2500],perm[2500:]
# Fit preference persistence only on training people. Likelihood for the induced
# B order within the shared set, conditional on the A order.
freq=defaultdict(int)
for i in train:
    a,b=pairs[i]
    order=tuple(a.index(x) for x in b)
    for j in range(len(b)-1):
        freq[tuple(sorted(order[j:])),order[j]]+=1
def loss(beta):
    return sum(n*(math.log(sum(math.exp(-beta*j) for j in remaining))+beta*chosen)
               for (remaining,chosen),n in freq.items())
beta=minimize_scalar(loss,bounds=(0,10),method='bounded').x
artifact=json.dumps({'beta':float(beta),'rule':'least predicted price prefix including default'})
(p/'investigator.json').write_text(artifact+'\n')
beta=json.loads((p/'investigator.json').read_text())['beta']
metrics=defaultdict(lambda:np.zeros(6))
n=changed=people=distinct=0
worst=0
for i in test:
    a,b=pairs[i]
    if len(a)<2:continue
    people+=1
    weights={x:math.exp(-beta*j) for j,x in enumerate(a)}
    for d in a:
        n+=1
        cheap=sorted([x for x in a if price[x]<price[d]],key=price.get)
        menu=[d]+cheap
        pred=lambda s:sum(weights[x]*price[x] for x in s)/sum(weights[x] for x in s)
        opts=[menu[:j] for j in range(1,len(menu)+1)]
        chosen=min(opts,key=pred)
        allmenus=[[d,*s] for k in range(len(cheap)+1) for s in itertools.combinations(cheap,k)]
        assert pred(chosen)<=min(map(pred,allmenus))+1e-10
        old=min(a[:a.index(d)+1],key=price.get)
        oracle=min(b[:b.index(d)+1],key=price.get)
        favorite=lambda s:min(s,key=b.index)
        strategic=favorite(menu)
        # Best response to the unrestricted direct report under its actual range.
        distinct+=strategic!=oracle
        changed+=(b.index(old)>b.index(d))
        opts2={'default':(d,[d]),'old':(old,[old]),'veto_old':(favorite([d,old]),list(set([d,old]))),
            'verified_B':(oracle,[oracle]),'strategic_B':(strategic,menu),
            'learned_menu':(favorite(chosen),chosen),'full_delegate':(b[0],list(a)),
            'private_unrestricted':(min(a,key=price.get),[min(a,key=price.get)])}
        for k,(x,s) in opts2.items():
            metrics[k]+=[price[d]-price[x],b.index(d)-b.index(x),b.index(x)>b.index(d),len(s)-1,x==b[0],1]
        worst=max(worst,len(allmenus))
out=dict(source=hashlib.sha256(src.read_bytes()).hexdigest(),beta=beta,train_nll=loss(beta),untrained_nll=loss(0),n=n,people=people,
  profitable_misreports=distinct,old_losses=changed,max_menus=worst,
  metrics={k:(v/v[-1]).tolist()[:5] for k,v in metrics.items()})
(p/'results.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
