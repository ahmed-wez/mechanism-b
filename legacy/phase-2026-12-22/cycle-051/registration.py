"""Compile a registration experiment for the useful precursor without identifying nuisance labels."""
import json
from functools import lru_cache
from itertools import permutations,product
from pathlib import Path
from remedy import move

perms=tuple(permutations(range(3)))
worlds=tuple(product((False,True),perms,perms))

def read(world,v):
    exchange,banks,lanes=world
    a,b=banks[v//3],lanes[v%3]
    return (b,a) if exchange else (a,b)


def compile_tree(full):
    @lru_cache(None)
    def build(ids):
        answers={(i if full else worlds[i][:2]) for i in ids}
        if len(answers)==1:
            exchange,banks,_=worlds[ids[0]]
            return 0,dict(index=int(exchange),banks=banks)
        options=[]
        for address in range(9):
            groups={}
            for i in ids:groups.setdefault(read(worlds[i],address),[]).append(i)
            if len(groups)==1:continue
            children={str(bits):build(tuple(group)) for bits,group in groups.items()}
            options.append((1+max(d for d,_ in children.values()),address,
                            {bits:t for bits,(_,t) in children.items()}))
        depth,address,children=min(options,key=lambda x:x[:2])
        return depth,dict(address=address,children=children)
    return build(tuple(range(len(worlds))))


if __name__=='__main__':
    depth,method=compile_tree(False)
    path=Path(__file__).with_name('registration-method.json')
    path.write_text(json.dumps(method,indent=2)+'\n')
    method=json.loads(path.read_text())
    trials=served=shifted=0
    for world in worlds:
        node=method
        while 'address' in node:
            node=node['children'][str(read(world,node['address']))]
        for address in range(9):
            label=read(world,address)[node['index']]
            bank=node['banks'].index(label)
            root=3*bank+1
            rights=(root-1,root)
            trials+=1
            served+=move(9,root,address,rights,1) is not None
            shifted+=move(9,root,(address+3)%9,rights,1) is not None
    assert trials==served and shifted==0
    print(json.dumps(dict(wirings=len(worlds),qualified_runs=served,
                          post_read_diversion_served=shifted,
                          targeted_depth=depth,full_identification_depth=compile_tree(True)[0]),indent=2))
