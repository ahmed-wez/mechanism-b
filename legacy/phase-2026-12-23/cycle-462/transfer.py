"""Compile read programs for two sequential, exactly specified decisions."""
from functools import cache
from itertools import product, combinations
from pathlib import Path
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'cycle-439'))
from allocation import TABLES, laws, MENUS, WEIGHTS

fit = (laws[1] + 1e-9) / (1 + 256e-9)

def sites(tree):
    if tree[0] == 'act':
        return set()
    return {(tree[1], tree[2])} | sites(tree[3]) | sites(tree[4])

def evaluate(tree, bits, keys):
    used = []
    while tree[0] == 'read':
        key = keys.index((tree[1],tree[2]))
        used.append(key)
        tree = tree[3 + bits[key]]
    return tree[1], used

def investigate(t, follow, records):
    get = lambda gen,j: records[(gen,j)]['trees']['H']
    trees = [get('parent',t)] + [get('child',j) for j in follow]
    keys = sorted(set.union(*(sites(tr) for tr in trees)))
    # Each job originally forbids reading its own target. A persistent device
    # forbids all three withheld sites in both phases; skip incompatible menus.
    if any(s in [t,*follow] for _,s in keys):
        return None
    worlds = list(product(range(2),repeat=len(keys)))
    acts,paths = [],[]
    mass=[]; hidden=[]
    for w in worlds:
        answers=[evaluate(tr,w,keys) for tr in trees]
        acts.append([a for a,_ in answers]); paths.append([p for _,p in answers])
        masks=[np.ones(256,dtype=bool) for _ in range(3)]
        for bit,(panel,s) in zip(w,keys):
            masks[panel] &= TABLES[:,s]==bit
        mass.append([np.prod([law[m].sum() for m in masks]) for law in (fit,laws[2])])
        hidden.append([[laws[2][m]@TABLES[m,j]/max(laws[2][m].sum(),1e-300) for m in masks] for j in follow])
    acts=np.array(acts); mass=np.array(mass); hidden=np.array(hidden)
    assert np.all(mass[:,0]>0) and np.allclose(mass.sum(0),1)
    empty=(-1,)*len(keys)
    @cache
    def compatible(state):
        return np.array([all(b<0 or b==v for b,v in zip(state,w)) for w in worlds])
    def change(state,i,v):
        return state[:i]+(v,)+state[i+1:]
    program={}
    @cache
    def solve(state,stage):
        mask=compatible(state)
        choices=(set(map(tuple,acts[mask])) if stage==3 else set(acts[mask,stage]))
        if len(choices)==1:
            val=0 if stage else sum(solve(state,j) for j in (1,2))/2
            program[(state,stage)]=('done',([int(a) for a in next(iter(choices))] if stage==3 else int(next(iter(choices)))))
            return val
        prob=mass[mask,0].sum()
        options=[]
        for i,v in enumerate(state):
            if v<0:
                expected=1.
                for bit in (0,1):
                    nxt=change(state,i,bit)
                    expected+=mass[compatible(nxt),0].sum()/prob*solve(nxt,stage)
                options.append((expected,i))
        val,i=min(options)
        program[(state,stage)]=('read',i)
        return val
    solve(empty,0)
    def execute(state,stage,w):
        solve(state,stage)
        while program[state,stage][0]=='read':
            i=program[state,stage][1]
            state=change(state,i,w[i])
        return state, program[state,stage][1]
    result=np.zeros(9)
    for idx,w in enumerate(worlds):
        insured,vector=execute(empty,3,w)
        assert vector==acts[idx].tolist()
        old=empty
        for i in paths[idx][0]:
            old=change(old,i,w[i])
        prepared,a=execute(empty,0,w)
        assert a==acts[idx,0]
        for stage in (1,2):
            patched,b=execute(old,stage,w)
            final,c=execute(prepared,stage,w)
            assert b==c==acts[idx,stage]
            compatible_old=compatible(old)
            ambiguous=len(set(acts[compatible_old,stage]))>1
            # Private override chooses on the same actual terminal evidence using fitted law.
            means=[]
            for panel in range(3):
                m=np.ones(256,dtype=bool)
                for bit,(k,s) in zip(final,keys):
                    if panel==k and bit>=0:m &= TABLES[:,s]==bit
                means.append(fit[m]@TABLES[m,follow[stage-1]]/fit[m].sum())
            perms=MENUS['triangle']
            override=int(np.argmax(np.round([WEIGHTS['P'][list(p)]@means for p in perms],12)))
            y=hidden[idx,stage-1]
            pr=lambda act: WEIGHTS['P'][list(perms[act])]@y
            welfare=lambda act: WEIGHTS['H'][list(perms[act])]@y
            result+=mass[idx,1]/2*np.array([ambiguous,len(paths[idx][0])+len(paths[idx][stage]),
                len(keys)-patched.count(-1),len(keys)-final.count(-1),pr(c),pr(override),welfare(c),welfare(override),len(keys)-insured.count(-1)])
    encoded={str(stage)+"/"+"".join("?" if b<0 else str(b) for b in state):op for (state,stage),op in program.items()}
    (ROOT/"recipes"/(f"{t}-{follow[0]}-{follow[1]}.json")).write_text(json.dumps(encoded))
    return dict(target=t,follow=follow,physical_sites=keys,worlds=len(worlds),metrics=result.tolist())

data=json.loads((ROOT.parent/'cycle-439/controllers.json').read_text())
records={(r['training'],r['t']):r for r in data if r['menu']=='triangle'}
rows=[]
(ROOT/'recipes').mkdir(exist_ok=True)
for t in range(8):
    for follow in combinations([j for j in range(8) if j!=t],2):
        r=investigate(t,follow,records)
        if r: rows.append(r)
print("admissible",len(rows),"means",np.mean([r['metrics'] for r in rows],axis=0))
(ROOT/'results.json').write_text(json.dumps(rows,indent=1))
