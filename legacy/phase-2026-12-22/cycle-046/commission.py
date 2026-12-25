"""Actively identify the cheapest sound tab position using sacrificial orders."""
from itertools import product
from functools import lru_cache
from pathlib import Path
import json
from handoff import press

positions=('feed','stage','holder')
routes=('early','late')
queries=tuple(product(range(2),range(3)))

def answer(world,query):
    route,node=query
    return int(node<world[route])

def installation(world):
    # A good order touches all three. A diverted one may touch any prefix.
    longest=max(world)
    return positions[longest] if longest<3 else 'no position'

@lru_cache(None)
def plan(worlds):
    labels={installation(w) for w in worlds}
    if len(labels)==1:
        return 0,dict(install=labels.pop())
    options=[]
    for q in queries:
        halves=[tuple(w for w in worlds if answer(w,q)==bit) for bit in (0,1)]
        if all(halves):
            children=[plan(h) for h in halves]
            options.append((1+max(depth for depth,_ in children),q,children))
    depth,q,children=min(options,key=lambda row:row[:2])
    return depth,dict(query=q,child=[t for _,t in children])

if __name__=='__main__':
    worlds=tuple(product(range(4),repeat=2))
    depth,tree=plan(worlds)
    root=Path(__file__).resolve().parent
    (root/'procedure.json').write_text(json.dumps(tree,indent=2)+'\n')
    inherited=json.loads((root/'procedure.json').read_text())
    for w in worlds:
        node=inherited
        while 'query' in node:
            node=node['child'][answer(w,node['query'])]
        assert node['install']==installation(w)
    node=inherited
    trace=[]
    while 'query' in node:
        r,p=node['query']
        observed=press(1,routes[r],positions[p]).receipt[-1]
        trace.append([routes[r],positions[p],observed])
        node=node['child'][observed]
    print(json.dumps(dict(worlds=len(worlds),worst_case_orders=depth,
                         fresh_fixture_trace=trace,installation=node['install']),indent=2))
