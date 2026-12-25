"""Compile two-output predictions, test candidates and stop on exact target."""
from pathlib import Path
import json
from actuators import masks,measure,NAMES,np,ROOT

def run(n,k,sign,order):
    x=masks(n);actual=sign*measure(x,k,sign)
    singles=actual[1<<np.arange(n)]
    predicted=x.astype(float)@singles
    # T2-128 needs just the neutral command and magnitudes of 56 in both signs.
    err=abs(predicted[:,0]-56); spill=abs(predicted[:,1])
    rank=np.argsort(np.maximum(err,spill),kind='stable') if order=='joint' else np.argsort(err,kind='stable')
    seen=set([0,*list(1<<np.arange(n))]);best=56;command=0
    for i in rank:
        if i not in seen and len(seen)>=1+n+32:break
        seen.add(int(i))
        if actual[i,1]==0 and abs(actual[i,0]-56)<best:
            best=int(abs(actual[i,0]-56));command=int(i)
        if best==0:break
    ideal=int(abs(actual[actual[:,1]==0,0]-56).min())
    return dict(kernel=k,sign=sign,order=order,reads=len(seen),command=command,
                realized=actual[command].tolist(),error=best,optimal_error=ideal)
if __name__=='__main__':
    train=[run(8,k,s,o) for k in NAMES for s in (1,-1) for o in ('joint','private')]
    def score(o):
        rs=[r for r in train if r['order']==o]
        return sum(r['error'] for r in rs),sum(r['reads'] for r in rs)
    o=min(('joint','private'),key=score)
    out=dict(selected=o,train=train,test=[run(12,k,s,v) for k in NAMES for s in (1,-1) for v in ('joint','private')])
    (ROOT/'cancellation.json').write_text(json.dumps(out,indent=2)+'\n')
    print(o)
    for r in out['test']:
        if r['order']==o: print(r['kernel'],r['sign'],r['realized'],r['reads'],r['optimal_error'])
