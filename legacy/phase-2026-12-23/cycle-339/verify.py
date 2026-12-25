"""Independent one-bit baseline with raw median anchors and chronological matching."""
from pathlib import Path
import tarfile,json
import numpy as np
root=Path(__file__).resolve().parent.parent
results=json.loads((root/'cycle-339/results.json').read_text())
for key,band in [('g_dev',1),('i_test',3),('z_test',4)]:
    ids=np.load(root/'cycle-328'/(key+'.npz'))['ids']
    samples={}
    with tarfile.open(root/'cycle-327/table1.tar.gz') as f:
        for m in f:
            if not m.name.endswith('.dat'):continue
            i=int(Path(m.name).stem)
            if i not in ids:continue
            v=np.loadtxt(f.extractfile(m))[:,2+3*band:5+3*band]
            v=v[(np.isfinite(v).all(1))&(v[:,1]>0)&(v[:,2]>0)&(v[:,2]<.15)]
            samples[i]=v[np.argsort(v[:,0])]
    metrics=[]
    for a,b in ids:
        x,y=samples[a],samples[b]
        u,v=32,32
        actions=np.array([x[0,1]>y[0,1],np.median(x[:32,1])>np.median(y[:32,1])])
        rows=[]
        while u<len(x) and v<len(y):
            t,s=x[u,0],y[v,0]
            if abs(t-s)<=10/1440 and min(t,s)>max(x[31,0],y[31,0]):
                rows.append(.5+(actions.astype(int)-.5)*np.sign(x[u,1]-y[v,1]))
                u+=1
                v+=1
            elif t<s:u+=1
            else:v+=1
        metrics.append(np.mean(rows,0))
    means=np.mean(metrics,0)
    assert np.isclose(means[0],results[key]['scores'][4][1])
    print(key, 'first/median one-bit private scores', *means)
