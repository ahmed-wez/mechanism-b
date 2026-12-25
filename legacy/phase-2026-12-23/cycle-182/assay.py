"""Synthesize physical experiments on an apparatus with unknown inherited readout orientation."""
from pathlib import Path
from itertools import product
from functools import lru_cache
import json,sys
prior=Path(__file__).resolve().parents[1]/'cycle-179'
sys.path.insert(0,str(prior))
from discovery import TRAIN,step,trial
from transfer import fit_outputs

root=json.loads((prior/'method.json').read_bytes())
tour=tuple(root['tour'])
# Two measured commissioning fixtures; the copy deployed in service has an unknown type.
fixtures=(TRAIN,tuple((s,y^int(i//2==2)) for i,(s,y) in enumerate(TRAIN)))
models=[]
for real in fixtures:
    ok,table=fit_outputs(tuple((s,0) for s in root['edges']),tour,trial(real,tour))
    assert ok;models.append(table)

def plan(target,types=(0,1),ordered=False):
    cases=tuple((r,z,0) for r in types for z in range(4))
    @lru_cache(None)
    def visit(active,left,last):
        answers={target[z] for r,z,s in active}
        if len(answers)==1:return (0,0),('result',answers.pop())
        if not left:return None,None
        best=None;tree=None
        for op in range(5): # standards 0/1, specimens A/B, reset
            if ordered and last and op==2: continue
            groups={}
            for r,z,s in active:
                if op==4:ns,y=0,2
                else:ns,y=step(models[r],s,op if op<2 else (z>>(op-2))&1)
                groups.setdefault(y,[]).append((r,z,ns))
            subs={y:visit(tuple(g),left-1,last or op==3) for y,g in groups.items()}
            if any(v[0] is None for v in subs.values()):continue
            val=(1+max(v[0][0] for v in subs.values()),len(active)+sum(v[0][1] for v in subs.values()))
            if best is None or val<best:best=val;tree=(op,{y:v[1] for y,v in subs.items()})
        return best,tree
    for n in range(1,10):
        score,tree=visit(cases,n,False)
        if tree is not None:return score,tree
    raise ValueError
def replay(tree,r,z):
    s=0;ops=[]
    while tree[0]!='result':
        op,children=tree
        if op==4:s,y=0,2
        else:s,y=step(fixtures[r],s,op if op<2 else (z>>(op-2))&1)
        tree=children[str(y)];ops.append(op)
    return tree[1],ops
def run():
    result={}
    for name,target in [('A',[0,1,0,1]),('different',[0,1,1,0]),('both',[0,0,0,1])]:
        for ids,order in [((0,),False),((1,),False),((0,1),False),((0,1),True)]:
            score,t=plan(target,ids,order)
            blob=json.dumps(t,separators=(',',':')).encode();image=json.loads(blob)
            traces=[]
            for r in ids:
                for z in range(4):
                    a,ops=replay(image,r,z);assert a==target[z]
                    traces.append(ops)
            assert max(map(len,traces))==score[0] and sum(map(len,traces))==score[1]
            k=f'{name}_{len(ids)}_{ids[0]}_{int(order)}'
            result[k]=dict(worst=score[0],mean=score[1]/len(traces),tree=image,traces=traces,size=len(blob))
    Path('assays.json').write_text(json.dumps(result,indent=2))
    for k,v in result.items():print(k,v['worst'],v['mean'])
if __name__=='__main__':run()
