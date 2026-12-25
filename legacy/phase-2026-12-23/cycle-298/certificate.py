"""Exact compatibility bounds for arbitrary communication when self-service is available."""
from disclosure import HERE,W,pc,exact_physical_weights
from functools import lru_cache
from itertools import combinations
import json,numpy as np
src=json.loads((HERE.parent/'cycle-296/results.json').read_text())
rows=json.loads((HERE/'results.json').read_text())
out=[]
for n in (36,72,108):
    row=next(r for r in src if r['n']==n);law=np.array(row['model'])
    def ceiling(types):
        @lru_cache(None)
        def dp(mask,val):
            ws=W[(W&mask)==val];weights=law[ws];N=len(types)*int(weights.sum())
            t=np.concatenate([ws^(255*(ws>>j&1)) for j in types]);wt=np.tile(weights,len(types))
            ones=[int(wt@(t>>k&1)) for k in range(8)]
            score=sum(max(x,N-x) for x in ones)
            if mask.bit_count()<2:
                for k in range(8):
                    b=1<<k
                    if b&mask:continue
                    score=max(score,dp(mask|b,val)+dp(mask|b,val|b))
            return score
        return dp(0,0)
    H=[ceiling([j]) for j in range(8)]
    gaps={(i,j):H[i]+H[j]-ceiling([i,j]) for i,j in combinations(range(8),2)}
    assert min(gaps.values())>=0
    isolated=[j for j in range(8) if all(g>0 for pair,g in gaps.items() if j in pair)]
    for r in (q for q in rows if q['n']==n):
        s=next(x for x in src if x['n']==n and x['paid']==r['paid'])
        pool=r['plans'][16];excluded=[]
        for j in range(8):
            p,h=r['plans'][2*j:2*j+2]
            assert H[j]==h['fit'][j]['raw_clients']
            # A private best response breaks every private tie toward client accuracy.
            if j in isolated and p['fit'][j]['raw_clients']<H[j]:excluded.append(j)
            for k,plan in enumerate(r['plans']):
                acts=bytes.fromhex(plan['acts']);raw=0
                for w,wt in enumerate(law.tolist()):
                    want=w^(255 if w>>j&1 else 0);raw+=wt*(8-(acts[w]^want).bit_count())
                assert raw==plan['fit'][j]['raw_clients']
        outside=s['future_fit'][0]/(20*int(sum(law)))
        # Nonexcluded participating types cannot improve on H's private score
        # while satisfying their participation constraint. If they decline,
        # grant the founder its outside research as well.
        unbound=sum(outside if j in excluded else max(outside,r['plans'][2*j+1]['fit'][j]['science']) for j in range(8))/8
        rec=dict(n=n,paid=r['paid'],isolated=isolated,excluded=excluded,outside=outside,
                 unbound_ceiling=unbound,binding=r['beneficiary']['fit_science'],
                 min_pair_gap=min(gaps.values())/int(sum(law)),
                 compatible=[list(pair) for pair,v in gaps.items() if not v])
        print(n,r['paid'],isolated,excluded,round(rec['binding']-unbound,4),flush=True)
        out.append(rec)
(HERE/'certificate.json').write_text(json.dumps(out,indent=2)+'\n')
