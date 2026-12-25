"""An exhaustive archive/state construction that preserves future scientific calibration."""
from collections import defaultdict
from functools import lru_cache
from fractions import Fraction as F
from itertools import product
import json
from calibration import LAWS,PROBES,TEST,aim,observed
from continuation import OFFSETS,build

WORLD=tuple(product(LAWS,(0,)+OFFSETS))

def encode(g,d,k):
    i=LAWS.index(g)
    if d:
        j=i*len(OFFSETS)+OFFSETS.index(d)
        if len(LAWS)+j<k:return len(LAWS)+j
    return i

def decode(code):
    if code<len(LAWS):return LAWS[code],0
    i,j=divmod(code-len(LAWS),len(OFFSETS))
    return LAWS[i],OFFSETS[j]

def optimal_cluster(pool,channel):
    # A stored coefficient vector from the profitable actor can leave several possible base laws.
    @lru_cache(None)
    def recurse(gs):
        if len(gs)<2:return 0
        choices=[]
        for trial in PROBES:
            parts=defaultdict(list)
            for g in gs:parts[observed(g,trial,channel)].append(g)
            if len(parts)>1:choices.append(len(gs)+sum(recurse(tuple(v)) for v in parts.values()))
        return min(choices)
    return recurse(tuple(pool))

def audit():
    groups=defaultdict(list)
    for g,d in WORLD:groups[build(g,d)].append(g)
    totals={c:sum(optimal_cluster(gs,c) for gs in groups.values()) for c in ('cash','both')}
    rows=[]
    for k in (27,32,64,99,128,243,256):
        live=set();cash=harm=0
        for g,d in WORLD:
            code=encode(g,d,k);live.add(code);saved,chosen=decode(code)
            assert saved==g
            for x in TEST:
                delta=aim(build(saved,chosen),x)-aim(g,x)
                cash+=4 if delta==0 else 6*int(d!=0 and delta==d*x)
                harm+=min(abs(delta),3)
        denom=len(WORLD)*len(TEST)
        # Independent optimum via allocation of register codes across g.
        # Group sizes refer to equally likely target variants including the unchanged mode.
        dp={0:0}
        for g in LAWS:
            nxt={}
            for n,val in dp.items():
                for codes in range(1,10):
                    if n+codes<=k:nxt[n+codes]=max(nxt.get(n+codes,-1),val+codes-1)
            dp=nxt
        assert F(cash,denom)==4+F(2*max(dp.values()),len(WORLD))
        rows.append(dict(capacity=k,used=len(live),mean_cash=F(cash,denom),
                         mean_reserve_loss=F(harm,denom),next_generation_errors=0))
    return dict(worlds=len(WORLD),safe_programs=len(LAWS),current_only_programs=len(groups),
                current_only_ambiguous_worlds=sum(len(gs) for gs in groups.values() if len(gs)>1),
                restoration_assays_total=totals,frontier=rows)
if __name__=='__main__':print(json.dumps(audit(),default=str,indent=2))
