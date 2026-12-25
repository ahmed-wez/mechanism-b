"""Exact finite calibration trees for decision-relevant uncertainty."""
import json
from functools import lru_cache
from fractions import Fraction
from repair import masks,measure,NAMES,np,ROOT

def solve():
    Y=np.array([measure(masks(12),k,1) for k in NAMES])
    v=Y[:,:,1]
    @lru_cache(None)
    def partitions(s):
        idx=np.array(s);data=v[idx]
        cheapest={}
        for cmd,read in enumerate(data.T):
            groups=tuple(sorted(tuple(idx[read==z].tolist()) for z in np.unique(read)))
            if len(groups)<2:continue
            item=(int(read@read),cmd)
            if groups not in cheapest or item<cheapest[groups]:cheapest[groups]=item
        return cheapest
    rows=[]
    for left,k in enumerate(NAMES):
        primary=(Y[left,:,0]-56)**2
        feasible=np.where(v==0,primary,10**7)
        optimal=feasible==feasible.min(1)[:,None]
        for objective in ('exposure','reads'):
            @lru_cache(None)
            def tree(s):
                consistent=np.flatnonzero(optimal[list(s)].all(0))
                if len(consistent):return 0,0,{'terminal':int(consistent[0])}
                options=[]
                for groups,(now,cmd) in partitions(s).items():
                    branches=[tree(g) for g in groups]
                    spill=now+sum(b[0] for b in branches)
                    reads=len(s)+sum(b[1] for b in branches)
                    key=(spill,reads,cmd) if objective=='exposure' else (reads,spill,cmd)
                    options.append((key,spill,reads,cmd,groups,branches))
                _,spill,reads,cmd,groups,branches=min(options,key=lambda x:x[0])
                return spill,reads,{'command':cmd,'outcomes':{int(v[g[0],cmd]):b[2] for g,b in zip(groups,branches)}}
            spill,reads,policy=tree(tuple(range(6)))
            rows.append(dict(left=k,objective=objective,exposure=str(Fraction(spill,6)),reads=str(Fraction(reads,6)),
                private_oracle_errors=np.sqrt(feasible.min(1)).astype(int).tolist(),policy=policy))
    return rows
if __name__=='__main__':
    rows=solve();(ROOT/'renewal.json').write_text(json.dumps(rows,indent=2)+'\n')
    for r in rows: print(r['left'],r['objective'],r['exposure'],r['reads'])
