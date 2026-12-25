"""Best client score if the founder can bind the inquiry but retain final action control."""
from disclosure import HERE,W,pc
from functools import lru_cache
import json,numpy as np
source=json.loads((HERE.parent/'cycle-296/results.json').read_text())
results=json.loads((HERE/'results.json').read_text());out=[]
for row,r in zip(source,results):
    model=np.array(row['model']);V=np.array(row['future_fit'],dtype=np.int64);retained=[]
    for j in range(8):
        @lru_cache(None)
        def dp(m,v):
            ws=W[(W&m)==v];wt=model[ws];target=ws^(255*(ws>>j&1))
            S=255^W[:,None]^target
            p=((V[S]%65536)@wt).astype(object)+((V[S]//65536)@wt).astype(object)*65536
            h=pc[S]@wt
            best=max(int(h[a]) for a in np.flatnonzero(p==max(p)))
            if m.bit_count()<2:
                for i in range(8):
                    b=1<<i
                    if m&b:continue
                    best=max(best,dp(m|b,v)+dp(m|b,v|b))
            return best
        retained.append(dp(0,0)==r['plans'][2*j+1]['fit'][j]['raw_clients'])
    out.append(dict(n=r['n'],paid=r['paid'],can_retain=retained))
    print(r['n'],r['paid'],sum(retained))
(HERE/'hybrid.json').write_text(json.dumps(out,indent=2)+'\n')
