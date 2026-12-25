"""Decision-dependent communication and state repair on recorded Kepler photometry."""
from pathlib import Path
import sys,json,os
from functools import lru_cache
from itertools import product
import numpy as np
archive=Path(__file__).resolve().parents[1]/'cycle-184'
sys.path.insert(0,str(archive))
from replay import quarter,scans
packet=json.loads((archive/'packet.json').read_text());seeds=tuple(packet['seed'])
root=Path.cwd()
try:
    os.chdir(archive)
    scans_by_q={q:scans(*quarter(q),packet['width']) for q in range(5,12)}
finally:os.chdir(root)
catalog={5:344.11218,7:479.98746,8:613.17869,10:749.20260,11:885.91042}
@lru_cache(None)
def options(q,history):
    t,depth=scans_by_q[q];bp=packet['binary_period']
    eligible=(abs((t-packet['reference']+bp/2)%bp-bp/2)>.60)&(depth>=.45*packet['depth'])
    p=np.median(np.diff(history));k=np.maximum(1,np.rint((t-history[-1])/p))
    gate=np.abs(t-history[-1]-k*p)<4
    def pick(mask):
        indices=np.flatnonzero(mask)
        return float(t[indices[np.argmax(depth[indices])]]) if len(indices) else None
    return pick(eligible&gate),pick(eligible)
def step(hist,v):return hist if v is None else hist+(v,)
def replay(bits,default=None):
    h=seeds;reports=[];uses=[]
    for q,b in enumerate(bits,5):
        pair=options(q,h);uses.append(pair[0]!=pair[1])
        v=pair[b if default is None or pair[0]==pair[1] else default];reports.append(v);h=step(h,v)
    return reports,uses
def match(q,v):return v is not None and q in catalog and abs(v-catalog[q])<.35
def main():
    reference=json.loads((archive/'results.json').read_text())['chronology']
    for i,name in [(0,'shared_lead'),(1,'reset')]:
        assert replay([i]*7)[0]==[r['time'] for r in reference[name]]
    worlds={};byq=[set() for _ in range(7)];errors=lost=extra=post=0;witness=None
    # Late notice: issue as if guided, then receive the actual broad instruction
    # before the next quarter. Score later *correctly instructed* investigations.
    for bits in product(range(2),repeat=7):
        correct,query=replay(bits); h=seeds
        for j,(b,v) in enumerate(zip(bits,correct)):
            q=j+5
            if query[j]:byq[j].add(h)
            if b==1 and query[j]:
                wrong=options(q,h)[0];s=step(h,wrong);dif=[]
                for i in range(j+1,7):
                    z=options(5+i,s)[bits[i]];s=step(s,z)
                    if z!=correct[i]:
                        dif.append(i+5);lost+=int(match(i+5,correct[i]) and not match(i+5,z));extra+=int(match(i+5,z) and not match(i+5,correct[i]))
                errors+=1;post+=bool(dif)
                if dif and witness is None:witness=dict(bits=bits,late=q,wrong=wrong,correct=v,later=dif)
            h=step(h,v)
        worlds[''.join(map(str,bits))]=dict(reports=correct,queries=query)
    # Adversarial input, deterministic online protocols, authority bit initially
    # private and independent, exact response due before next quarter.
    totals=[sum(w['queries']) for w in worlds.values()]
    from collections import Counter
    out=dict(hist=Counter(totals),byq=[len(s) for s in byq],expected=sum(totals)/128,
        delays=errors,later_changed=post,matched_lost=lost,matched_gained=extra,witness=witness,worlds=worlds)
    Path('traces.json').write_text(json.dumps(out,indent=1)+'\n')
    print({k:v for k,v in out.items() if k!='worlds'})
if __name__=='__main__':main()
