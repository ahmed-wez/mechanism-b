"""Selective correction before and after a founder's own terminal investigation."""
from pathlib import Path
from collections import Counter
from math import comb
import hashlib,json,sys
import numpy as np
p=Path(__file__).parent
sys.path.insert(0,str(p.parent/'cycle-215'))
from records import records
bit=lambda x:int(hashlib.sha256(str(x).encode()).hexdigest(),16)%2
rows=[r for r in records(*sys.argv[1:]) if bit(r[0])==bit(r[2])==1]
L=[3,4,7,8,11,12,15,16]
def upstream(j):
    a=1+4*((j-3)//4)
    return (a,a+1)
def safe_delta(challenger,inc,k):
    gain=sum(k.get(i,-10) for i in set(upstream(challenger))-set(upstream(inc)))
    loss=sum(k.get(i,10) for i in set(upstream(inc))-set(upstream(challenger)))
    return gain-loss
counts=Counter()
for _,t,w in rows:
    k=dict(t['reveals'])
    cert=[j for j in L if k.get(j)==10]
    best=max(w[j] for j in L)
    tops=[j for j in L if w[j]==best]
    n=len(tops)
    baseline_work=9/(n+1) if best==10 else 8
    whole=lambda j:sum(w[i] for i in upstream(j))+w[j]
    baseline=np.mean([whole(j) for j in tops])
    if cert:
        visible=lambda j:sum(k.get(i,0) for i in upstream(j))
        opts=[j for j in cert if visible(j)==max(map(visible,cert))]
        # E[whole | private default, human measurements] when a ten is already seen.
        hidden=[j for j in L if j not in k]
        m=len(hidden);c=len(cert)
        keep=sum(comb(m,z)*(.25**z)*(.75**(m-z))*c/(c+z) for z in range(m+1))
        alt=np.mean(list(map(visible,opts)))
        expected=keep*np.mean(list(map(visible,cert)))+(1-keep)*(np.mean(list(map(visible,hidden))) if m else 0)
        if alt>expected+1e-10:
            counts['early_offers']+=1
            counts['early_private_gain']+=baseline_work
            counts['early_whole_gain']+=np.mean(list(map(whole,opts)))-baseline
    # Ex post known incumbent terminal and anonymous priority order. Require a
    # strict whole-route gain on every completion of the unrevealed upstream values.
    for j in tops:
        ranked=[(safe_delta(h,j,k),h) for h in cert]
        if not ranked:continue
        bound,h=max(ranked)
        if bound>0:
            assert w[h]==w[j] and whole(h)-whole(j)>=bound
            counts['late_probability_mass']+=1/n
            counts['late_whole_gain']+=(whole(h)-whole(j))/n
counts['trials']=len(rows)
out=dict(counts)
for key in ('early_private_gain','early_whole_gain','late_probability_mass','late_whole_gain'):
    out[key+'_mean']=counts[key]/len(rows)
(p/'timing.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
