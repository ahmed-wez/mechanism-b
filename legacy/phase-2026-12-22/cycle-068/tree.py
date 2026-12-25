"""Build a common version tree to certify pair checks across branching releases."""
from itertools import combinations
import json
def certify(offers):
    versions=set.union(*map(set,offers))
    components={v:{v} for v in versions}
    links=sorted(((sum(a in s and b in s for s in offers),a,b)
                  for a,b in combinations(sorted(versions),2)),reverse=True)
    chosen=[];score=0
    for w,a,b in links:
        if a in components[b]:continue
        merged=components[a]|components[b]
        for v in merged:components[v]=merged
        chosen.append((a,b));score+=w
    goal=sum(len(s)-1 for s in offers)
    return dict(tree=chosen,connected=(goal==score),deficit=goal-score)
def main():
    fork=[{0,1},{1,2},{1,3}]
    cycle=[{0,1},{1,2},{0,2}]
    fixed=[{0,1},{1,2},{0,1,2}]
    rows=[certify(z) for z in (fork,cycle,fixed)]
    assert [r['connected'] for r in rows]==[True,False,True]
    return rows
if __name__=='__main__':print(json.dumps(main(),indent=2))
