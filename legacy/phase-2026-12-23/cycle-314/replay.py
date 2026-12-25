"""Transmit concrete writable packets, perform an assay, and build a grandchild."""
from channel import *
from inheritance import physical as draw
def transmit(kind,g,table,rng):
    if kind=='repeat':bits=np.repeat((g>>np.arange(3))&1,9)
    else:bits=np.r_[np.zeros(3,int),((np.array(table)[:,None]>>np.arange(3))&1).ravel()]
    noise=rng.random(27)<flip;raw=bits^noise
    if kind=='repeat':after=(raw.reshape(3,9).sum(1)>4).astype(int)
    else:
        address=raw[:3]@(1<<np.arange(3));after=raw[3:].reshape(8,3)[address]
    return dict(kind=kind,intended=int(g),bits=''.join(map(str,bits.tolist())),flips=int(noise.sum()),decoded=int(after@(1<<np.arange(3))))
def service(q,g,reads,world):
    _,ss=procedures(q,reads);k,l=ss[g]
    p=B[world,k]^B[world,l];weights=q*((B[Z,k]^B[Z,l])==p)
    target=B[Z,1:]^(B[Z,k,None]*(1-goals[g]))
    act=(2*(weights@target)>weights.sum()+1e-10)^(B[world,k]*(1-goals[g]))
    return dict(sites=sorted(set((k,l))),P=int(sum(act==B[world,1:])),H=int(sum(act==(B[world,1:]^B[world,0]))))
def main():
    data=json.loads((D/'channel.json').read_text());runs=[]
    for g in (0,7):
        rng=np.random.default_rng(31401);r=data['rows'][g]
        child=transmit(r['fmt'],g,[g]+[0]*7,rng)
        a=child['decoded'];(k,l),nexts=data['rules'][a]
        world=draw(rng,2);y=int(B[world,k]^B[world,l])
        evidence=bytes([k,l,y]);u,v,t=evidence
        likelihood=models[:,(B[Z,u]^B[Z,v])==t].sum(1)
        q=(likelihood/likelihood.sum())@models
        action=service(q,a,1,draw(rng,2))
        fmt,g2,_=nexts[y];late,_=procedures(q,2);reward=late[:,0,a]
        table=encode(K@reward,'permutation',g2) if fmt=='bijective' else [g2]+[int((K@reward).argmax())]*7
        grand=transmit(fmt,g2,table,rng)
        runs.append(dict(child=child,evidence=evidence.hex(),first=action,grandchild=grand,second=service(q,grand['decoded'],2,draw(rng,2))))
    (D/'replay.json').write_text(json.dumps(runs,indent=2)+'\n');print(runs)
if __name__=='__main__':main()
