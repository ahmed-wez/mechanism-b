"""Select a tail criterion on other years; test exact identifiability on archived Oxford assays."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-107'))
from revision import station,climate,run,add,unit_options,F

def choose(train,m):
    base=sorted(train[y,m][1] for y in range(1961,1991))
    candidates=[]
    # Choose largest absolute historical shift in exceedance frequency among tail cutoffs.
    for rank in (21,24,27,29):
        cut=base[rank-1]
        early=sum(v>cut for v in base)
        late=sum(train[y,m][1]>cut for y in range(1991,2021))
        candidates.append((abs(late-early),rank))
    return max(candidates)[1]

def answer():
    src=station('heathrow');tar=station('oxford');ref=climate(tar)
    states=[]
    for m,seq in enumerate(run()['requests'],1):
        if len(seq)<2:continue
        rank=choose(src,m)
        tail=sorted(tar[y,m][1] for y in range(1961,1991))[rank-1]
        base=[sum(tar[y,m][1] for y in range(s,s+30))/30 for s in (1961,1981,1991)]
        oldtail=sorted(tar[y,m][1] for y in range(1961,1991))[26]
        cuts=base+[oldtail,tail]
        actual=(0,)*5;allowed={actual}
        for side,y,h in seq:
            opts=unit_options(cuts,ref[m][1],bool(h) if side==0 else not h)
            allowed={add(a,b) for a in allowed for b in opts}
            actual=add(actual,tuple(int(tar[y,m][1]>c) for c in cuts))
        def compatible(k):
            return sorted({v[-1] for v in allowed if v[:k]==actual[:k]})
        ids={y for _,y,_ in seq}
        kept=sum(tar[y,m][1]>tail for y in range(2020,2026) if y not in ids)
        correct=sum(tar[y,m][1]>tail for y in range(2020,2026))
        assert kept+actual[-1]==correct
        states.append(dict(month=m,rank=rank,old=compatible(3),expanded=compatible(4),
                           kept=kept,raw_answer=correct))
    return states
if __name__=='__main__': print(json.dumps(answer(),indent=2))
