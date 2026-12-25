"""Independent scalar replay of future signatures, cell bounds and release gate."""
from pathlib import Path
from collections import Counter,defaultdict
import sys,zipfile,json,hashlib
import numpy as np
p=Path(__file__).parent
r=json.loads((p/'results.json').read_text())
f=json.loads((p/'family.json').read_text())
with zipfile.ZipFile(sys.argv[1]) as z:
    def read(s):
        v=[list(map(int,line.split(b','))) for line in z.open('optdigits.'+s)]
        return [(sum((n>=8)<<j for j,n in enumerate(row[:-1])),row[-1]) for row in v]
    tr,te=read('tra'),read('tes')
a=np.load(p/'audit.npz')
adapt,cal,serve=np.split(np.random.default_rng(207).permutation(len(te)),[600,1000])
assert list(a['serve'])==list(serve) and list(a['truth'])==[y for _,y in te]
perm=np.random.default_rng(206).permutation(len(tr))
caps=[16,64,256,1200,3823]
sets={c:set() for c in caps}
zeros=0
for i in serve:
    image,y=te[i]
    dist=65
    for j,t in enumerate(perm,1):
        x,lab=tr[t]
        d=(x^image).bit_count()
        if d<dist: dist,old=d,lab
        if j in sets:
            sets[j].add(bytes([old]+[te[h][1] if (te[h][0]^image).bit_count()<dist else old for h in adapt]))
    zeros+=dist==0
for c in caps: assert len(sets[c])==f[str(c)]['signatures']
for name,h in r['frozen'].items():
    code=(p/(name+'.bin')).read_bytes()
    assert hashlib.sha256(code).hexdigest()==h
    grouped=defaultdict(Counter)
    for i in serve: grouped[code[i]][int(a['teacher'][i])]+=1
    assert sum(sum(g.values())-max(g.values()) for g in grouped.values())==r['rows'][name]['oracle_min_errors']
gate={}
for name in ('cal','serve'):
    ix=a[name]
    gate[name]={k:int((a[k][ix]!=a['truth'][ix]).sum()) for k in ('early','teacher')}
assert gate['cal']['early']<gate['cal']['teacher']
for m in range(1,8):
    balls={frozenset(q for q in range(2**m) if (q^x).bit_count()<=t) for x in range(2**m) for t in range(m)}
    assert len(balls)==m*2**m
print(gate,zeros)
(p/'verification.json').write_text(json.dumps(dict(gate=gate,exact_old_matches=zeros,distinct_serve_images=len(set(te[i][0] for i in serve)),family_counts={k:len(v) for k,v in sets.items()},cube_dimensions=list(range(1,8))),indent=2)+'\n')
