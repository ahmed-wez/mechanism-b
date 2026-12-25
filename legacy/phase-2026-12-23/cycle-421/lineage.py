"""Source-aware adaptive recovery. Each experiment joins evidence from two labs."""
from itertools import combinations,product,permutations
from functools import lru_cache
from pathlib import Path
import json
here=Path(__file__).resolve().parent
edges=list(combinations(range(4),2))
# Distinct possible transcripts per target under at most one corrupted lab.
worlds=set()
for value in range(3):
    for bad in range(4):
        incident=[i for i,e in enumerate(edges) if bad in e]
        for edits in product(range(3),repeat=len(incident)):
            obs=[value]*6
            for i,x in zip(incident,edits):obs[i]=x
            worlds.add((value,tuple(obs)))
worlds=sorted(worlds)
def solve(labels,binary=False):
    @lru_cache(None)
    def plan(ids,budget):
        answers={labels[worlds[i][0]] for i in ids}
        if len(answers)==1:return (0,0,{'answer':answers.pop()})
        if budget==0:return None
        best=None
        for e in range(6):
            children={x:tuple(i for i in ids if (int(worlds[i][1][e]!=0) if binary else worlds[i][1][e])==x) for x in range(3)}
            children={x:g for x,g in children.items() if g}
            if len(children)<2:continue
            sub={x:plan(g,budget-1) for x,g in children.items()}
            if any(v is None for v in sub.values()):continue
            cost=(1+max(v[0] for v in sub.values()),len(ids)+sum(v[1] for v in sub.values()))
            if best is None or cost[1]<best[1]:
                best=(*cost,{'edge':e,'next':{x:v[2] for x,v in sub.items()}})
        return best
    for budget in range(7):
        result=plan(tuple(range(len(worlds))),budget)
        if result is not None:return result
    raise ValueError("insufficient experiments")
def replay(tree,word):
    spent=0
    while 'edge' in tree:
        tree=tree['next'][str(word[tree['edge']])]
        spent+=1
    return tree['answer'],spent
policies={}
for name,labels in [('recover',(0,1,2)),('clear0',(0,1,1))]:
    depth,total,policies[name]=solve(labels)
    print(name,'minimax',depth,'sum path lengths',total,'transcripts',len(worlds))
file=here/'child.json'
file.write_text(json.dumps(policies,indent=2)+'\n')
for name,tree in json.loads(file.read_text()).items():
    clean=[]
    for v,word in worlds:
        answer,cost=replay(tree,word)
        assert answer==(v if name=='recover' else int(v!=0))
        if len(set(word))==1:clean.append(cost)
    print(name,'clean costs',clean)
# Independent generation of truthful route readings on fresh permuted fixtures.
# Parent chooses its protected tag in its own frame; second lab maps that tag via standards.
runs=0
for a,b in product(permutations(range(3)),repeat=2):
    for protected in range(3):
        record=a[protected]
        observations={a[k]:b[k] for k in range(3)}
        assert observations[record]==b[protected]
        runs+=1
print('honest frame replays',runs)

depth,total,tree=solve((0,1,1),binary=True)
print('binary-only clearance',depth,total)
