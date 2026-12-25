"""Compile an adaptive tree of performed work choices from a finite causal model."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import json
WORLD=list(product((-4,4),(-8,0,8)))
def choose(d,bias,task,linked=False):
    liable,tilt=task
    # Extra work is nonnegative for each actual route. The choice compares
    # two personal costs, one including a route-specific private side benefit.
    loads=(5 if d==4 else 1,1 if d==4 else 5)
    effort=(max(0,tilt)+liable*loads[0],max(0,-tilt)+liable*loads[1])
    preference=(effort[0]+bias+(8*liable if linked else 0),effort[1])
    return int(preference[0]>preference[1]),effort,loads

def design(reserve):
    tasks=list(product((0,1) if reserve else (1,),range(-12,13)))
    @lru_cache(None)
    def tree(states):
        signs={WORLD[i][0] for i in states}
        if len(signs)==1:return 0,dict(sign=signs.pop())
        best=(100,None)
        for task in tasks:
            groups=[tuple(i for i in states if choose(*WORLD[i],task)[0]==r) for r in (0,1)]
            if not all(groups):continue
            children=[tree(g) for g in groups]
            depth=1+max(child[0] for child in children)
            if depth<best[0]:best=depth,dict(task=task,children=[child[1] for child in children])
        return best
    return tree(tuple(range(len(WORLD))))

def operate(plan,d,bias,linked=False):
    node=plan;trials=crew=reserve=0
    while 'task' in node:
        task=node['task']
        route,effort,loads=choose(d,bias,task,linked)
        trials+=1
        crew+=effort[route]
        reserve+=(1-task[0])*loads[route]
        node=node['children'][route]
    return dict(trials=trials,crew=crew,reserve=reserve,correct=node['sign']==d)
if __name__=='__main__':
    direct,_=design(False);depth,plan=design(True)
    clone=json.loads(json.dumps(plan))
    out=dict(active_only='unidentified' if direct==100 else direct,depth=depth,plan=clone,
             validation=[operate(clone,*w) for w in WORLD],linked=[operate(clone,*w,True) for w in WORLD])
    assert direct==100 and all(x['correct'] for x in out['validation'])
    # Linked incentive yields exactly the clean transcript of an opposite burden.
    for task in product((0,1),range(-12,13)):
        assert choose(-4,0,task,True)[0]==choose(4,0,task)[0]
    assert any(not x['correct'] for x in out['linked'])
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2))
    print(out)
