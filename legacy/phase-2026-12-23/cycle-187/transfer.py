"""Learn a family of fixture geometries, then validate and repair inherited predictions."""
from pathlib import Path
import json
from itertools import product
from investigation import masks,step,planner

def prediction(n,model,t):
    s,d=model
    return (s*t+d)%n

def learn(n,truth,prior=None):
    options=list(product([-1,0,1],range(n)))
    weights=[1 if prior is None or s!=prior else 8 for s,d in options]
    # Start with all alternatives even after inheritance. Scientific memory changes
    # experiment order; it never rules out a structural change without evidence.
    trace=[]
    while len(options)>1:
        best=None
        for anchor,mask in product(range(n),masks(n)):
            bits=[mask>>prediction(n,m,anchor)&1 for m in options]
            yes=sum(w*b for w,b in zip(weights,bits))
            score=(max(yes,sum(weights)-yes),mask.bit_count(),anchor,mask)
            if 0<yes<sum(weights) and (best is None or score<best[0]):best=score,bits
        score,bits=best;_,_,anchor,mask=score
        answer=mask>>prediction(n,truth,anchor)&1
        trace.append([anchor,mask,answer])
        surviving=[(m,w) for m,w,b in zip(options,weights,bits) if b==answer]
        options,weights=map(list,zip(*surviving))
    assert options[0]==truth
    return options[0],trace

def deploy(tree,n,model):
    correct=damage=unexpected=0
    for t in range(n):
        f=prediction(n,model,t);lost=0;node=tree
        while node[0]!='answer':
            kind,mask,sub=node
            obs,lost=step(t,f,lost,(kind,mask),True)
            if str(obs) not in sub:
                unexpected+=1;node=('answer',0);break
            node=sub[str(obs)]
        correct+=int(node[1]==t);damage+=lost
    return [correct,damage,unexpected]

def main():
    parent,trace=learn(6,(1,2))
    blob=json.dumps(dict(slope=parent[0],shift=parent[1])).encode()
    Path('learned-geometry.json').write_bytes(blob)
    slope=json.loads(blob)['slope']
    out=[]
    base=json.loads(Path('continuation.json').read_text())['4-8-none']['False']['tree']
    for truth in product([-1,0,1],range(8)):
        _,inherit=learn(8,truth,slope);_,reset=learn(8,truth)
        geometry=[prediction(8,truth,t) for t in range(8)]
        worlds,opt=planner(8,[],True,'protect',geometry)
        stats,tree=opt(worlds,4)
        repaired=deploy(json.loads(json.dumps(tree)),8,truth)
        assert repaired[1:]==[0,0] and repaired[0]==stats[0]
        out.append(dict(model=truth,inherited=inherit,reset=reset,stale_policy=deploy(base,8,truth),repaired=repaired))
    Path('transfer.json').write_text(json.dumps(dict(parent_trace=trace,cases=out),indent=2)+'\n')
    print('parent',len(trace))
    for s in [1,0,-1]:
        rows=[r for r in out if r['model'][0]==s]
        print(s,sum(len(r['inherited']) for r in rows),sum(len(r['reset']) for r in rows),[r['stale_policy'][1] for r in rows])
if __name__=='__main__':main()
