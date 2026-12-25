"""Compile and repair a response language, then use it on other job sizes."""
from lineage import *
from functools import lru_cache
def candidates(max_k):
    ks=range(1,max_k+1)
    # Generate expressions by composing unit, load, addition and saturation.
    pool={tuple(ks):'k',tuple(1 for _ in ks):'1'}
    for _ in range(2):
        current=list(pool.items())
        for a,pa in current:
            for b,pb in current:
                for op,fn in [('add',lambda x,y:x+y),('min',min)]:
                    vec=tuple(fn(x,y) for x,y in zip(a,b))
                    if max(vec)<=2*max_k:pool.setdefault(vec,(op,pa,pb))
    return pool
def apply(expr,k):
    if expr=='1':return 1
    if expr=='k':return k
    op,a,b=expr;x,y=apply(a,k),apply(b,k)
    return x+y if op=='add' else min(x,y)
def forecast(program,k):
    layer={'root':k};total=0
    while layer:
        nxt=Counter()
        for site,count in layer.items():
            node=program[site];units=apply(node['response'],count)
            total+=units
            for target in node['recipients']:nxt[target]+=units
        layer=nxt
    return total
def ground(net,k):
    layer={'root':k};total=0
    while layer:
        nxt=Counter()
        for site,count in layer.items():
            units,children=net.actuate(site,count);total+=units;nxt.update(dict(children))
        layer=nxt
    return total
def train(world,bank,inherited):
    old=json.loads(inherited) if inherited else {'graph':{},'mode':'unit traces'}
    graph={};front=['root'];calls=0;labor=0;revisions=[]
    mode=old['mode']; pool=candidates(16)
    def probe(site,n):
        nonlocal calls,labor
        bank.pay('prepay controlled sample',34)
        units,out=world.actuate(site,n)
        bank.receive(33-units);calls+=1;labor+=units
        return units,[name for name,_ in out]
    while front:
        site=front.pop(0)
        if site in graph:continue
        y,edges=probe(site,1)
        prior=old['graph'].get(site,{}).get('response','k')
        p=prior
        # Challenge proxy on a merged load. On failure, generate a new
        # experiment by separating still-compatible candidate responses.
        two,edges2=probe(site,2)
        assert edges2==edges
        evidence={1:y,2:two}
        if any(apply(prior,k)!=v for k,v in evidence.items()):
            mode='discriminate generated responses';revisions.append(site)
        if mode!='unit traces':
            subset=[v for v in pool if all(v[k-1]==z for k,z in evidence.items())]
            while len(subset)>1:
                def score(k):
                    counts=Counter(v[k-1] for v in subset)
                    return max(counts.values()),k
                n=min(range(1,17),key=score)
                z,_=probe(site,n)
                subset=[v for v in subset if v[n-1]==z]
            if not subset:raise ValueError('unresolved response class')
            p=pool[subset[0]]
        graph[site]={'response':p,'recipients':edges,'evidence':evidence}
        front+=edges
    image=json.dumps({'mode':mode,'graph':graph},sort_keys=True)
    bank.pay('synthesize validate copy',4)
    predictions=[forecast(json.loads(image)['graph'],n) for n in range(1,5)]
    assert predictions==[ground(world,n) for n in range(1,5)]
    return image,dict(predicted=predictions,calls=calls,labor=labor,mode=mode,revisions=revisions,nodes=list(graph))
if __name__=='__main__':
    w=Wallet(560);img=None;out=[]
    for g in range(1,4):
        net=Workshop(g);before=w.n;img,record=train(net,w,img)
        record['paid']=before-w.n;record['image']=json.loads(img);out.append(record)
    (root/'discovery.json').write_text(json.dumps(out,indent=2))
    print([{k:v for k,v in r.items() if k!='image'} for r in out])
