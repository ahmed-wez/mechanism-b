"""Commission and falsify a reference-free diagnostic for relabeled job-local displays."""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import combinations,permutations,product
from fractions import Fraction as F
from pathlib import Path
import json,runpy

root=Path(__file__).resolve().parent
env=runpy.run_path(str(root.parent/'cycle-036'/'lever.py'))
old=json.loads((root.parent/'cycle-036'/'lever.json').read_text())['policy']
modes=('left only','right only','both','reverse right')
labels=tuple(permutations(range(3)))
lab={w[1:]:tuple(env['press'](w,m) for m in modes) for w in env['worlds']}
groups=defaultdict(set)
for (w,f),row in zip(env['cases'],env['rows']):
    key=''.join(str(row[k]) for k in env['triple'])
    groups[key].add(w[1:])

def shape(seq):
    seen={}
    return tuple(seen.setdefault(v,len(seen)) for v in seq)

def compile_group(routes):
    # Build simulated recodings of the actual calibrated response vectors only.
    states=[(r,p,tuple(p[v] for v in lab[r])) for r,p in product(sorted(routes),labels)]
    @lru_cache(None)
    def search(indices,remaining):
        answers={states[i][0] for i in indices}
        if len(answers)==1:return 0,0,{'route':answers.pop()}
        best=None
        for k in remaining:
            branches=defaultdict(list)
            for i in indices:branches[states[i][2][k]].append(i)
            if len(branches)==1:continue
            children={v:search(tuple(g),tuple(j for j in remaining if j!=k))
                      for v,g in branches.items()}
            if any(t is None for t in children.values()):continue
            worst=1+max(t[0] for t in children.values())
            total=len(indices)+sum(t[1] for t in children.values())
            if best is None or (worst,total)<best[:2]:
                best=worst,total,dict(press=k,children={str(v):t[2] for v,t in children.items()})
        return best
    fixed=next(ids for size in range(5) for ids in combinations(range(4),size)
               if len({shape([lab[r][k] for k in ids]) for r in routes})==len(routes))
    worst,total,tree=search(tuple(range(len(states))),tuple(range(4)))
    return tree,list(fixed),worst,F(total,len(states))

def execute(tree,w,p):
    steps=0
    while 'press' in tree:
        k=tree['press']; steps+=1
        tree=tree['children'][str(p[env['press'](w,modes[k])])]
    return tuple(tree['route']),steps

def run():
    methods={};stats={};counts=Counter();wrong=Counter()
    for key,routes in sorted(groups.items()):
        tree,fixed,worst,avg=compile_group(routes)
        methods[key]=tree
        stats[key]=dict(fixed=fixed,worst=worst,mean=str(avg))
    for (w,_),row in zip(env['cases'],env['rows']):
        key=''.join(str(row[k]) for k in env['triple'])
        for p in labels:
            route,steps=execute(methods[key],w,p)
            assert route==w[1:]
            counts[steps]+=1
            setting=old[key]['setting']
            result=p[env['press'](w,setting)] if setting else 0
            wrong['inherited']+=tuple(old[key]['outputs'][str(result)])!=w[1:]
            if not setting:continue
            # The map may change arbitrarily between strokes. During a stroke
            # all pointers share it. Use one known stop at a time.
            for later in labels:
                v=env['press'](w,setting)
                decoded=0 if p[v]==p[0] else 1 if later[v]==later[1] else 2
                assert tuple(old[key]['outputs'][str(decoded)])==w[1:]
                wrong['paired_cases']+=1
    return dict(settings=modes,methods=methods,by_transcript=stats,
                stable_histogram=dict(counts),checks=dict(wrong))
if __name__=='__main__':
    result=run()
    (root/'reference.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['by_transcript'],result['stable_histogram'],result['checks'])
