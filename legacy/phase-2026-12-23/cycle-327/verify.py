"""Score submitted selections against independently decoded source photometry."""
import io,json,tarfile
from pathlib import Path
import numpy as np
from bisect import bisect_left

artifact=json.loads(Path('traces.json').read_text())
ids=[i for pair in artifact['ids'] for i in pair]
assert len(ids)==len(set(ids))
stars={}
with tarfile.open('table1.tar.gz') as tar:
    for i in ids:
        raw=np.loadtxt(io.BytesIO(tar.extractfile(f'table1/{i}.dat').read()))
        stars[i]=sorted((t,y) for t,y,e in raw[:,[5,6,7]] if 0<e<.15 and y>0 and np.isfinite([t,y,e]).all())
pair_conflicts=[]
for n,(a,b) in enumerate(artifact['ids']):
    aa,bb=stars[a],stars[b]
    centers=np.median([v for _,v in aa[:32]]),np.median([v for _,v in bb[:32]])
    stop=max(aa[31][0],bb[31][0])
    choices=[]
    j=32
    for t,y in aa[32:]:
        if t<=stop:
            continue
        j=bisect_left(bb,(max(t-10/1440,stop),-np.inf),lo=j)
        while j<len(bb) and bb[j][0]<=stop:
            j+=1
        if j<len(bb) and abs(bb[j][0]-t)<=10/1440:
            choices.append(np.array([y,bb[j][1]]))
            j+=1
    conflict=[]
    for name,traces in artifact['data'].items():
        logs=traces[n]
        assert len(logs)==len(choices)
        for m,r in zip(choices,logs):
            ex=np.abs(m-centers)
            i=r[2]
            assert r[3]==m[i] and r[4]==ex[i]
            h=.5*(1+np.sign(ex[i]-ex[1-i]))
            p=.5*(1+np.sign(m[1-i]-m[i]))
            assert [h,p]==r[:2]
            if name=='child':
                # exact shortfall from two wins even with full knowledge
                other=(1-h)+(1-p)
                conflict.append(2-max(h+p,other))
    pair_conflicts.append(np.mean(conflict))
def paired(x,y,col):
    return np.array([np.mean(np.array(a)[:,col])-np.mean(np.array(b)[:,col])
                     for a,b in zip(artifact['data'][x],artifact['data'][y])])
rng=np.random.default_rng(3272)
res={}
for x,y,col in [('child','historical',0),('child','frozen',0),('private','child',1)]:
    diff=paired(x,y,col)
    cis=np.quantile(rng.choice(diff,(10000,len(diff))).mean(1),[.025,.975])
    res[x+'-'+y]=[diff.mean(),*cis]
print(json.dumps(dict(oracle_shortfall=np.mean(pair_conflicts),paired=res),indent=2))
