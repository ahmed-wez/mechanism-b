"""Transmit scientific updates, rebuild lossy descendants, and value their investigations."""
from pathlib import Path
from math import comb,gcd,ceil
from functools import lru_cache,reduce
from itertools import combinations
import sys,json, numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-288'))
from inheritance import fit,rebuild,assay,exact_physical_weights,physical
W=np.arange(256);pop=np.array([int(i).bit_count() for i in W]);dist=pop[W[:,None]^W]
def protocol(log,observe):
    rows=[];temp=log.copy()
    for t in range(36):
        a=rebuild(temp,'uniform_completion',[[0,0]]*3);tree=a.design()
        mask=val=0
        def read(j):
            nonlocal val,mask
            b=observe(t,j);mask|=1<<j;val|=b<<j;return b
        while True:
            _,j,p=tree(mask,val,2-mask.bit_count())
            if j<0:break
            read(j)
        q=fit(temp)['uniform_completion']*((W&mask)==val)
        j=max((i for i in range(8) if not mask>>i&1),key=lambda i:min(q[W>>i&1==0].sum(),q[W>>i&1==1].sum()))
        if read(j)!=(p>>j&1):
            for i in range(8):
                if not mask>>i&1:read(i)
        rows.append([mask,val]);temp.append([mask,val])
    return rows
def transmit(prior,branch):
    bits=[];log=branch['log']
    def emit(t,j):
        m,v=log[t];assert m>>j&1
        b=v>>j&1;bits.append(b);return b
    assert protocol(prior,emit)==log
    # Replay only at the donor, to recover the vote increments omitted from the
    # previous report. The recipient receives the counts, not the seed.
    rng=np.random.default_rng(branch['seed']);counts=[0]*6;halves=[[0]*6 for _ in range(2)]
    for idx,(m,v) in enumerate(log):
        w=physical(rng,2);assert w&m==v
        cue=int(rng.integers(3));slot=2*cue+int(cue!=0);counts[slot]+=1;halves[idx%2][slot]+=1
    # Six counters of known sum 36 via stars and bars, independent of the answers.
    bars=[sum(counts[:i])+i-1 for i in range(1,6)]
    rank=sum(comb(b,k) for k,b in enumerate(bars,1))
    width=(comb(41,5)-1).bit_length()
    bits.extend((rank>>i)&1 for i in range(width))
    blob=np.packbits(bits).tobytes()
    stream=iter(np.unpackbits(np.frombuffer(blob,dtype=np.uint8)).tolist())
    recovered=protocol(prior,lambda t,j:next(stream))
    number=sum(next(stream)<<i for i in range(width))
    rev=[]
    for k in range(5,0,-1):
        b=max(b for b in range(k-1,41) if comb(b,k)<=number)
        rev.append(b);number-=comb(b,k)
    bs=[-1]+rev[::-1]+[41];decoded=[y-x-1 for x,y in zip(bs,bs[1:])]
    assert number==0 and decoded==counts and recovered==log and not any(stream)
    shards=[]
    for offset,part in enumerate(halves):
        rank=sum(comb(sum(part[:i])+i-1,i) for i in range(1,6))
        block=bytes(x for pair in log[offset::2] for x in pair)+rank.to_bytes(2,'little')
        assert len(block)==38
        shards.append(block.hex())
    return dict(shards=shards,bytes=len(blob),hex=blob.hex(),reads=branch['reads'],votes=counts,header_bits=width)
def science(prior,extra):
    a=rebuild(prior+extra,'uniform_completion',[[0,0]]*3)
    t=a.design();p=[assay(t,w) for w in range(256)]
    # net scientific service: correct forecasts at the eight sites, less paid reads
    value=np.array([20*(8-(pred^w).bit_count())-3*m.bit_count() for w,(pred,m) in enumerate(p)])
    return a,value
def utility(vals,K,r):
    v0,va,vb,vab=map(int,vals)
    if r: # r identical copies, scale to integer survival counts
        d=comb(8,r);return (d-comb(8-K,r))*vab+comb(8-K,r)*v0
    return 56*v0+7*K*(va+vb-2*v0)+K*(K-1)*(vab-va-vb+v0)
def optimize(model,vals,r,held,actual):
    u=[utility(vals,k,r) for k in range(9)];G=reduce(gcd,[abs(v-u[0]) for v in u]) or 1
    norm=np.array([(v-u[0])//G for v in u],dtype=object)
    route={}
    @lru_cache(None)
    def tree(m,v):
        ws=W[(W&m)==v];wt=model[ws];mass=int(sum(wt))
        obj=acc=0;acts=[]
        for j in range(8):
            target=ws^(255*(ws>>j&1));K=8-dist[:,target]
            # Separately accumulate integer masses before computing larger products.
            hist=np.array([(K==k)@wt for k in range(9)])
            values=norm@hist;correct=K@wt
            ids=np.flatnonzero(values==max(values));b=int(ids[np.argmax(correct[ids])])
            obj+=int(values[b]);acc+=int(correct[b]);acts.append(b)
        best=(obj,acc,0);dec=(-1,acts)
        if m.bit_count()<2:
            for i in range(8):
                if m>>i&1:continue
                b=1<<i;l=tree(m|b,v);t=tree(m|b,v|b)
                score=(l[0]+t[0],l[1]+t[1],l[2]+t[2]-mass)
                if score>best:best=score;dec=(i,[])
        route[m,v]=dec
        return best
    tree(0,0)
    def eval_on(law,values):
        hist=[0]*9
        for w,n in enumerate(law.tolist()):
            m=v=0
            while route[m,v][0]!=-1:
                b=1<<route[m,v][0];m|=b;v=w&m
            for j,b in enumerate(route[m,v][1]):hist[8-(b^w^(255*(w>>j&1))).bit_count()]+=n
        N=sum(hist);den=comb(8,r) if r else 56
        return dict(errors=sum(n*(8-k) for k,n in enumerate(hist))/N,
                    future=sum(n*utility(values,k,r) for k,n in enumerate(hist))/(N*den*20*int(sum(law))),
                    K=hist)
    return dict(fit=eval_on(model,vals),target=eval_on(held,actual),first=route[0,0][0])
def run():
    old=json.loads((HERE.parent/'cycle-288/results.json').read_text())
    prior=old['stages'][-1]['log'];held=exact_physical_weights();results=[]
    for b in old['fresh']:
        if b['method']!='uniform_completion':continue
        log=b['log'];packet=transmit(prior,b)
        a,full=science(prior,log);model=np.array([1+256*a.archive.get(w,0) for w in W])
        ys=[science(prior,part)[1] for part in ([],log[::2],log[1::2])]+[full]
        vals=[int(y@model) for y in ys];actual=[int(y@held) for y in ys]
        rows={str(r):optimize(model,vals,r,held,actual) for r in range(76//packet['bytes']+1)}
        results.append(dict(seed=b['seed'],packet=packet,fit_values=[u/(20*int(sum(model))) for u in vals],
                            target_values=[u/(20*int(sum(held))) for u in actual],options=rows))
        print(b['seed'],packet['bytes'],[(r,round(d['target']['future'],4),round(d['target']['errors'],3)) for r,d in rows.items()],flush=True)
    return results
if __name__=='__main__':
    out=run();(HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
