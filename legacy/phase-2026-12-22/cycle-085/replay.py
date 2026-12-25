"""Enumerate physical histories independently of the optimizing value recursion."""
from commitment import MAPS, F, solve, ok, read
from collections import Counter
from itertools import product
import json

def replay(maps,stake):
    policy={k:{} for k in ('opening','read','jobs')}
    predicted=solve(maps,F(1,4),stake,'both',policy)
    totals=[F(0)]*6; cases=[]; event_prob=F(0)
    for m,old,flags in product(maps,range(8),range(1,8)):
        support=tuple(range(8)); paid=0
        while (op:=policy['opening'][support]) is not None:
            paid+=1; support=tuple(s for s in support if not ((s^old)>>op&1))
        def possible(mapping,o):
            fixed=[mapping[j] for j in range(3) if not flags>>j&1]
            return [s for s in range(8) if all(not ((s^o)>>i&1) for i in fixed)]
        counts=Counter(s for mapping in maps for o in support for s in possible(mapping,o))
        index=lambda counts:tuple(counts.get(s,0) for s in range(8))
        op=policy['read'][index(counts)]
        actual=possible(m,old)
        for state in actual:
            evidence={s:n for s,n in counts.items() if op<0 or read(s,op)==read(state,op)}
            jobs=policy['jobs'][index(evidence)]
            wrong=sum(bool(jobs>>j&1) and not ok(state,j) for j in range(2))
            income=4*jobs.bit_count()-F(paid,4)-int(op>=0)
            weight=F(1,len(maps)*56*len(actual))
            for i,v in enumerate([income,int(bool(wrong)),wrong,jobs.bit_count()-wrong,paid,int(op>=0)]):totals[i]+=weight*v
            if wrong:
                event_prob+=weight
                cases.append(dict(old=old,flags=flags,final=state,read=op,jobs=jobs))
    assert tuple(totals)==predicted
    return dict(stake=str(stake),metrics=list(map(str,totals)),cash=str(totals[0]-stake*totals[1]),
                probability=str(event_prob),examples=cases[:4])
out={k:[replay(m,F(stake)) for stake in [10,11,12,13]] for k,m in [('learned',(MAPS[0],)),('reset',MAPS)]}
print(json.dumps(out,indent=2))
