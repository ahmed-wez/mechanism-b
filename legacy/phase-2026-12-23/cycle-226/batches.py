"""Calculate laws of paired batch totals without individual identifiers."""
import json,math
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
amounts=np.array([0,150,300,450,550,700,850,1000])
row=json.loads((P/'depth_results.json').read_text())['3'][1]
def group(z,n):
    hist=np.array([[1.]])
    z=np.asarray(z);cells=np.maximum(np.stack((z[8:],z[:8]-z[8:])),0)
    # Columns count refusals; rows sum offers in units of 50.
    for _ in range(n):
        nxt=np.zeros((hist.shape[0]+20,hist.shape[1]+1))
        for rejected in (0,1):
            for y,mass in zip(amounts//50,cells[rejected]):
                nxt[y:y+hist.shape[0],rejected:rejected+hist.shape[1]]+=mass*hist
        hist=nxt
    assert abs(hist.sum()-1)<1e-10
    Y,R=np.indices(hist.shape)
    cov=(hist*Y*R).sum()-(hist*Y).sum()*(hist*R).sum()
    cross=(z[:8]@amounts)*(z[:8]-z[8:]).sum()+cov*50/n
    assert abs(cross-amounts@(z[:8]-z[8:]))<1e-6
    return hist
out={}
for n in (1,2,4,8,16,32):
    a,b=(group(row[k],n) for k in ('ref','law'))
    tv=np.abs(a-b).sum()/2
    affinity=min(1.,np.sqrt(a*b).sum())
    batches=math.ceil(math.log(.1)/math.log(affinity))
    out[n]={'TV':tv,'best_equal_prior_accuracy':(1+tv)/2,'affinity':affinity,
            'sufficient_batches_error_5pct':batches,'receipts':batches*n}
(P/'batches.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
