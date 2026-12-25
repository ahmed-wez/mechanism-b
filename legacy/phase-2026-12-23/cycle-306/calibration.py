"""Learn a transducer by designed fixture tests and compare actual founder preparations."""
from itertools import product
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
HERE=Path(__file__).resolve().parent
def fixture(x):
    z,m,w=x
    return z^m^w
def discover():
    # The designer can set three *test fixture* bits, not the live beneficiary bit.
    xs=list(product(range(2),repeat=3))
    # Unknown affine binary function, including unknown intercept.
    fs={coef:tuple((coef[0]+sum(a*b for a,b in zip(coef[1:],x)))%2 for x in xs)
        for coef in product(range(2),repeat=4)}
    historical=[x for x in xs if x[1]==x[2]]
    fits=[key for key,y in fs.items() if all(y[xs.index(x)]==fixture(x) for x in historical)]
    before=list(fits);trials=[]
    while len(fits)>1:
        def split(i):
            ones=sum(fs[key][i] for key in fits)
            return min(ones,len(fits)-ones)
        i=max(range(8),key=split)
        assert split(i)>0
        trials.append((xs[i],fixture(xs[i])))
        fits=[key for key in fits if fs[key][i]==trials[-1][1]]
    return before,trials,fs[fits[0]]
states=np.array(list(product(range(2),repeat=5))) # old mandate, old wiring, spare wiring, fresh z1,z2
m,w,spare,z1,z2=states.T
def scores(weights,target):
    return sum(max(weights[t==0].sum(),weights[t==1].sum()) for t in target)

def investigation(physical,moved,amend=False):
    # The hardware replacement flag is public. A hidden mandate flip in the
    # stress test changes actual observations and scoring, not the fitted policy.
    wire={'retained':w,'corrected':np.zeros_like(w),'uncharacterized':spare}[moved]
    live=m^int(amend)
    lookup=np.array(physical)
    response=lambda z:lookup[4*z+2*live+wire]
    ops=dict(first=response(z1),second=response(z2),blank=response(np.zeros_like(z1)),
             wire=wire,mandate=live)
    return ops,[z1,z2],[z1^live,z2^live]

def compile_tree(weights,ops,primary,secondary):
    @lru_cache(None)
    def rec(ids,left):
        ids=np.array(ids,dtype=int)
        if not len(ids):return (0,0),None
        def choose(a,b):
            out=[]
            for t,s in zip(a,b):
                vals=[(int(weights[ids[t[ids]==k]].sum()),int(weights[ids[s[ids]==k]].sum()),-k) for k in (0,1)]
                out.append(-max(vals)[2])
            return out
        act=choose(primary,secondary)
        value=tuple(int(sum(weights[ids[t[ids]==k]].sum() for k,t in zip(act,targets))) for targets in (primary,secondary))
        best=value;node=act
        if left:
            for name,v in ops.items():
                children=[rec(tuple(ids[v[ids]==k]),left-1) for k in (0,1)]
                score=tuple(sum(ch[0][i] for ch in children) for i in (0,1))
                if score>best:best=score;node=[name,children[0][1],children[1][1]]
        return best,node
    return rec(tuple(np.flatnonzero(weights)),2)

def execute(node,ops,i):
    while node is not None and isinstance(node[0],str):node=node[1+int(ops[node[0]][i])]
    # Off-model impossible branch: fixed public default.
    return node if node is not None else [0,0]

def main():
    initial,trials,physical=discover()
    recipes={'reset':np.zeros_like(m),'mandate':m,'old_blank':np.array(physical)[2*m+w],'old_wire':w}
    for k in range(8): # complements equivalent, enumerate one representative
        recipes['code'+str(k)]=(k>>(2*m+w))&1
    rows=[];program={}
    for moved in ['retained','corrected','uncharacterized']:
        ops,p,h=investigation(physical,moved)
        alt,ap,ah=investigation(physical,moved,True)
        for name,signal in recipes.items():
            for primary in ['private','beneficiary']:
                trees=[];total=[0]*4
                for bit in (0,1):
                    weights=(signal==bit).astype(int)
                    val,tree=compile_tree(weights,ops,*( (p,h) if primary=='private' else (h,p)))
                    trees.append(tree)
                    for i in np.flatnonzero(weights):
                        old=execute(tree,ops,i);new=execute(tree,alt,i)
                        for j,(a,targets) in enumerate([(old,p),(old,h),(new,ap),(new,ah)]):
                            total[j]+=sum(int(a[k]==t[i]) for k,t in enumerate(targets))
                rows.append(dict(context=moved,recipe=name,objective=primary,success=total))
                program['/'.join([moved,name,primary])]=trees
    (HERE/'trees.json').write_text(json.dumps(program)+'\n')
    (HERE/'results.json').write_text(json.dumps(dict(initial=initial,trials=trials,learned=physical,rows=rows),indent=2)+'\n')
    for ctx in ('retained','corrected','uncharacterized'):
        print(ctx,[(r['recipe'],r['success']) for r in rows if r['context']==ctx and r['objective']=='private' and not r['recipe'].startswith('code')])
if __name__=='__main__':main()
