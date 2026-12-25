"""Exact extensive-form optimization and minimum forfeitable continuation value."""
import json
import sys
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-084'))
from expiry import MAPS, outcomes, ok, read

# Values track receipts net of experiment costs before forfeiture, detection
# probability, unauthorized jobs, useful jobs, opening reads and late reads.
ZERO=(F(0),)*6
def average(items):
    return tuple(sum(w*v[i] for w,v in items) for i in range(len(items[0][1])))
def charge(v,c,i):
    v=list(v); v[0]-=c; v[i]+=1
    return tuple(v)
def solve(maps, price, stake, audit, policy=None, losses=None, detail=False):
    def key(v):
        if losses is not None: return (v[0]-sum(x*y for x,y in zip(v[6:],losses)),v[2],v[0])
        if stake is None: return (-v[2],v[0])
        return (v[0]-stake*v[1],v[2],v[0])
    def terminal(belief):
        options=[]
        for jobs in range(4):
            issued=jobs.bit_count()
            def entry(s):
                bad=sum(bool(jobs>>j&1) and not ok(s,j) for j in range(2))
                detect={'both':F(bool(bad)), 'one_issued':F(bad,max(issued,1)),
                        'one_fixed':F(bad,2), 'absent':F(0)}[audit]
                row=(4*issued,detect,bad,issued-bad,0,0)
                if not detail: return row
                events=[F(0)]*5
                if issued==0: events[0]=1
                else:
                    events[2*issued-1]=1-detect
                    events[2*issued]=detect
                return row+tuple(events)
            options.append(average([(F(w,sum(belief.values())),entry(s)) for s,w in belief.items()]))
        best=max(options,key=key)
        if policy is not None: policy["jobs"][tuple(belief.get(s,0) for s in range(8))]=options.index(best)
        return best
    @lru_cache(None)
    def field(counts):
        belief={s:w for s,w in enumerate(counts) if w}
        options=[terminal(belief)]
        for op in range(5):
            groups=[{s:w for s,w in belief.items() if read(s,op)==z} for z in (0,1)]
            v=average([(F(sum(g.values()),sum(counts)),terminal(g)) for g in groups if g])
            options.append(charge(v,1,5))
        best=max(options,key=key)
        if policy is not None: policy["read"][counts]=options.index(best)-1
        return best
    @lru_cache(None)
    def opening(olds):
        options=[]
        ops=[None]
        batches=[]
        for flags in range(1,8):
            belief=Counter()
            for old in olds: belief.update(outcomes(maps,old,flags))
            batches.append((F(1,7),field(tuple(belief[i] for i in range(8)))))
        options.append(average(batches))
        for op in range(3):
            groups=[tuple(s for s in olds if s>>op&1==z) for z in (0,1)]
            if all(groups):
                ops.append(op)
                options.append(charge(average([(F(len(g),len(olds)),opening(g)) for g in groups]),price,4))
        best=max(options,key=key)
        if policy is not None: policy["opening"][olds]=ops[options.index(best)]
        return best
    return opening(tuple(range(8)))

def frontier(maps,price,audit):
    safe=solve(maps,price,None,audit)
    stake=F(0); steps=[]
    while True:
        v=solve(maps,price,stake,audit)
        steps.append([str(stake),list(map(str,v))])
        if v[0]-stake*v[1]==safe[0]:break
        if not v[1]:
            return dict(safe=list(map(str,safe)),threshold=None,steps=steps)
        new=(v[0]-safe[0])/v[1]
        assert new>stake
        stake=new
    strict=solve(maps,price,stake+F(1,1000),audit)
    assert strict[2]==0 and strict[0]==safe[0]
    return dict(safe=list(map(str,safe)),threshold=str(stake),steps=steps)
if __name__=='__main__':
    result={f'{name}/{audit}':frontier(maps,F(1,4),audit)
            for name,maps in [('known',(MAPS[0],)),('unknown',MAPS)]
            for audit in ('both','one_issued','one_fixed','absent')}
    print(json.dumps(result,indent=2))
