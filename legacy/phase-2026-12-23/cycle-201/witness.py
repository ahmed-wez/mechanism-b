"""Compile and replay a later-service decision for an exact separating example."""
import json,sys
from pathlib import Path
from itertools import combinations
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-199'))
from rights import options,admissible,dot
def main():
    rows=json.loads(Path('results.json').read_text())['records']
    wins=sum(r['robust'][2]['unlimited']<r['robust'][0]['unlimited'] for r in rows)
    row=next(r for r in rows if r['robust'][2]['unlimited']==0<r['robust'][0]['unlimited'])
    n,p,old=row['public_state'];types=admissible(n);pairs=list(combinations(range(3),2))
    Q=[(a,m) for a in options(n) if list(a)!=old and dot(p,a)<=dot(p,old) for m in [*pairs,(0,1,2)]]
    def gain(t,q):
        a,m=q
        return dot(t,a)-dot(t,old)+max(t[i] for i in m)-max(t)
    @lru_cache(None)
    def plan(S):
        answers=[]
        for i,j in pairs:
            feasible=[k for k in (i,j) if all(t[k]==max(t[i],t[j]) for t in S)]
            if not feasible:break
            answers.append(feasible[0])
        else:return dict(decisions=answers)
        best=None
        for q in Q:
            yes=tuple(t for t in S if gain(t,q)>=0);no=tuple(t for t in S if gain(t,q)<=0)
            size=max(len(yes),len(no))
            if size<len(S) and (best is None or size<best[0]):best=size,q,yes,no
        _,q,yes,no=best
        return dict(query=q,accept=plan(yes),decline=plan(no))
    tree=plan(tuple(types))
    def run(t,node):
        if 'decisions' in node:
            assert all(t[k]==max(t[i],t[j]) for (i,j),k in zip(pairs,node['decisions']))
            return 1
        v=gain(t,node['query']);return (run(t,node['accept']) if v>=0 else 0)+(run(t,node['decline']) if v<=0 else 0)
    out=dict(public_state=row['public_state'],type_count=len(types),tie_inclusive_paths=sum(run(t,tree) for t in types),plan=tree,
             cases_strictly_helped_by_announcement_vs_open=wins,open_regret=row['robust'][0]['unlimited'])
    print({k:v for k,v in out.items() if k!='plan'})
    Path('witness.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
