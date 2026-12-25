"""Resolve any number of impacted stations using a physically pooled subtree sensor."""
import json
from itertools import combinations
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parent

def identify(size,test):
    found=[]
    def visit(start,end):
        if not test(start,end):return
        if end-start==1:found.append(start);return
        middle=(start+end)//2
        visit(start,middle);visit(middle,end)
    visit(0,size)
    return tuple(found)

def run(n=32):
    out={}
    for k in range(4):
        worst=[0,0,0];cases=0
        for targets in combinations(range(n),k):
            stats=Counter()
            def observe(left,right):
                matches=sum(left<=x<right for x in targets)
                stats['queries']+=1
                stats['addresses']+=right-left
                stats['live_burden']+=matches
                return matches>0
            assert identify(n,observe)==targets
            worst=list(map(max,zip(worst,[stats['queries'],stats['addresses'],stats['live_burden']])))
            cases+=1
        out[k]=dict(cases=cases,worst=worst)
    return out
if __name__=='__main__':
    data=run()
    (root/'directory.json').write_text(json.dumps(data,indent=2)+'\n')
    print(data)
