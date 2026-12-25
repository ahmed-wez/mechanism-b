"""Learn shared completion capacity, then preserve feasible sets of named requests."""
from functools import lru_cache
from itertools import product,combinations
from pathlib import Path
import json


def subsets(items):
    return [s for size in range(len(items)+1) for s in combinations(items,size)]


def aliases(n):
    return [w for w in product(range(n),repeat=n) if w[0]==0
            and all(w[i]<=1+max(w[:i]) for i in range(1,n))]


def fixture(w,ports):
    # Each physical completion slot can accept only one simultaneous marker.
    return len({w[i] for i in ports})


def compile_tree(worlds):
    probes=[s for s in subsets(range(4)) if len(s)>=2]
    @lru_cache(None)
    def solve(ws):
        if len(ws)==1:return 0,{'map':ws[0]}
        options=[]
        for group in probes:
            children={}
            for w in ws:children.setdefault(fixture(w,group),[]).append(w)
            if len(children)<2:continue
            sub={k:solve(tuple(v)) for k,v in children.items()}
            cost=len(group)+2+max(v[0] for v in sub.values())
            options.append((cost,group,{k:v[1] for k,v in sub.items()}))
        cost,group,children=min(options,key=lambda row:row[:2])
        return cost,{'pulse':group,'outcomes':children}
    return solve(tuple(worlds))


def reconstruct(tree,truth):
    cost=0
    while 'map' not in tree:
        ports=tree['pulse']
        cost+=len(ports)+2
        tree=tree['outcomes'][str(fixture(truth,ports))]
    return tuple(tree['map']),cost


def schedules(world,jobs,blocked):
    possible=set()
    def visit(i,used,done):
        if i==len(jobs):
            possible.add(done)
            return
        visit(i+1,used,done)
        for port in jobs[i]:
            slot=world[port]
            if slot not in used:
                visit(i+1,used|{slot},done+(i,))
    visit(0,set(blocked),())
    return possible


if __name__=='__main__':
    root=Path(__file__).resolve().parent
    worlds=aliases(4)
    cost,tree=compile_tree(worlds)
    path=root/'method.json'
    path.write_text(json.dumps(tree,indent=2)+'\n')
    inherited=json.loads(path.read_text())
    jobs=((0,1),(1,2),(2,3),(0,3))
    counts=dict(cases=0,preserve=0,same_count_but_lost_option=0,false_independent_port_certificates=0)
    witness=None
    for w in worlds:
        inferred,strokes=reconstruct(inherited,w)
        assert inferred==w and strokes<=cost
        base=schedules(w,jobs,())
        naive=schedules(range(4),jobs,())
        for port in range(4):
            for cohort in subsets(range(4)):
                if not cohort:continue
                relevant={s for s in base if set(s)<=set(cohort)}
                after={s for s in schedules(inferred,jobs,(inferred[port],)) if set(s)<=set(cohort)}
                safe=relevant==after
                counts['cases']+=1
                counts['preserve']+=safe
                equal_count=max(map(len,relevant))==max(map(len,after))
                if equal_count and not safe:
                    counts['same_count_but_lost_option']+=1
                    if witness is None:
                        witness=dict(ports=w,cohort=cohort,reserved=port,lost=sorted(relevant-after)[0])
                before_guess={s for s in naive if set(s)<=set(cohort)}
                after_guess={s for s in schedules(range(4),jobs,(port,)) if set(s)<=set(cohort)}
                counts['false_independent_port_certificates']+=before_guess==after_guess and not safe
    print(json.dumps(dict(initial_worlds=len(worlds),worst_strokes=cost,counts=counts,
                          first_equal_count_case=witness),indent=2))
