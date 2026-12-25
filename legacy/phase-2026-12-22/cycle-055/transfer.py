"""Learn which supplementary offers to make after independently triggered faults."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import json

worlds=tuple(product(range(5),repeat=2))
targets=(3,5,7)
# deadline=5; each trace gives (routine completion, supplemental completion).
# None is unresolved. A trained worker's effort costs four and the wage varies.
traces={'late':(None,7),'early':(7,4)}

def value(t,world):
    late,punctual=world
    return 0 if t is None else late+punctual*(t<=5)

def act(world,trace,threshold,effort=4):
    baseline,supplement=trace
    wage=effort-threshold
    return value(supplement,world)-value(baseline,world)+wage>=effort

def design(kinds,full=False):
    probes=tuple(product(kinds,range(1,5)))
    outputs=[i if full else tuple(sum(world)>=z for z in targets)
             for i,world in enumerate(worlds)]
    @lru_cache(None)
    def solve(ids):
        if len({outputs[i] for i in ids})==1:return 0,{'label':outputs[ids[0]]}
        best=(100,None)
        for kind,k in probes:
            groups=[tuple(i for i in ids if act(worlds[i],traces[kind],k)==b) for b in (False,True)]
            if not all(groups):continue
            children=[solve(g) for g in groups]
            depth=1+max(c[0] for c in children)
            if depth<best[0]:
                best=depth,{'offer':[kind,k],'branch':[c[1] for c in children]}
        return best
    return solve(tuple(range(len(worlds))))

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    depth,tree=design(('early','late'))
    path=root/'method.json'
    path.write_text(json.dumps(tree,indent=2)+'\n')
    method=json.loads(path.read_text())
    counts=dict(offers=0,early=0,late=0,volunteers=0,wages=0,target_errors=0,
                earlier_or_new_completions=0,additional_misses_vs_routine=0,
                errors_if_prevention_adds_unobserved_unit_cost=0)
    for world in worlds:
        node=method
        while 'offer' in node:
            kind,k=node['offer']
            trace=traces[kind]
            yes=act(world,trace,k)
            counts['offers']+=1
            counts[kind]+=1
            counts['volunteers']+=yes
            counts['wages']+=yes*(4-k)
            actual=trace[int(yes)]
            counts['earlier_or_new_completions']+=int(yes and (trace[0] is None or actual<trace[0]))
            counts['additional_misses_vs_routine']+=int(trace[0] is not None and trace[0]<=5
                                                      and (actual is None or actual>5))
            node=node['branch'][int(yes)]
        for threshold,prediction in zip(targets,node['label']):
            counts['target_errors']+=(prediction!=act(world,(None,4),threshold,effort=threshold))
            counts['errors_if_prevention_adds_unobserved_unit_cost']+=(prediction!=(sum(world)>=threshold+1))
    assert not counts['target_errors']
    print(json.dumps(dict(worlds=len(worlds),target_decisions=len(targets)*len(worlds),
                          minimax_depth=depth,full_depth=design(('early','late'),True)[0],
                          late_only_identifies=design(('late',))[1] is not None,
                          replay=counts),indent=2))
