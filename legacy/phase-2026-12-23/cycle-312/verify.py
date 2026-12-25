"""Independent circuit synthesis and ex-ante selection with a scientific outside option."""
from experiment import D,fit,exact_physical_weights
from itertools import product
from check import token
import json,numpy as np
def decode(t):
    k,words=divmod(t,16384)
    return k,divmod(words,128)
def functions(a,b):
    def out(policy,y):
        k,words=decode(policy)
        return [(k>>i)&1 for i in range(3)]+[(words[y]>>i)&1 for i in range(7)]
    return list(zip(out(a,0),out(a,1),out(b,0),out(b,1)))
def direct(law,beneficiary):
    # Accumulate each real site's expected score for each action word separately.
    words=np.arange(128);sites=np.arange(1,8)
    answer=(words[:,None]>>np.arange(7))&1
    scores=np.zeros((8,2,128))
    for w,p in enumerate(law):
        truth=(w>>sites)&1
        if beneficiary:truth^=w&1
        matches=(answer==truth).sum(1)*p
        for k in range(8):scores[k,w>>k&1]+=matches
    return (scores[:,0,:,None]+scores[:,1,None,:]).ravel()
def main():
    data=json.loads((D/'results.json').read_text());parents=json.loads((D.parent/'cycle-288/results.json').read_text())['stages']
    new=data['new_records']; summary=[]
    # Unrestricted fan-out, free rails and inputs. One arbitrary nonwire table per gate.
    available={(0,0,0,0),(1,1,1,1),(0,0,1,1),(0,1,0,1)}
    for row in data['rows']:
        n=row['records'];s=parents[0 if n==36 else 1]
        log=[tuple(a) for a in s['log']+new[:max(0,n-72)]]
        law=fit(log)[row['method']];h=direct(law,True);p=direct(law,False)
        pub=np.flatnonzero(h>=h.max()-1e-9)
        private=np.flatnonzero(p>=p.max()-1e-9)
        assert min(len(set(functions(i,j))-available) for i in pub for j in private)==row['both']
        ceiling=-np.inf; witness=None
        for i in pub:
            k,(a,b)=decode(int(i));got=set()
            # Generate circuits by wiring any output to a legal rail, input or single LUT.
            for lut in product((0,1),repeat=4):
                pool=available|{lut}
                pub_ports=functions(i,i)
                choices=[{(f[2],f[3]) for f in pool if f[:2]==port[:2] and (j>=3 or f[2]==f[3])} for j,port in enumerate(pub_ports)]
                for wiring in product(*choices):
                    site=sum(x[0]<<j for j,x in enumerate(wiring[:3]))
                    words=[sum(x[y]<<j for j,x in enumerate(wiring[3:])) for y in (0,1)]
                    got.add((site*128+words[0])*128+words[1])
            ids=list(got)
            ceiling=max(ceiling,(p[i]+p[ids].max())/2)
        assert abs(ceiling-row['conditional_return'])<1e-8
        r=int(row['other']);i=int(row['public'])
        funcs=functions(i,r);gates=sorted(set(funcs)-available)
        grant=float(law@token(law))
        # The donor is available on the public half of jobs only.
        gap=float(p.max()-ceiling)
        separate_cost=min(len(set(functions(j,j))-available) for j in private)
        summary.append(dict(records=n,public=decode(i),other=decode(r),lut=gates,private_only_gates=separate_cost,
                            public_grant=grant,expected_grant=grant/2,unconditional_outside_gap=gap,
                            founder_accepts=grant/2>gap))
    (D/'checks.json').write_text(json.dumps(summary,indent=2)+'\n')
    for x in summary:print(x)
if __name__=='__main__':main()
