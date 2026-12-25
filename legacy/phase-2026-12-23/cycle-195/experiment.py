"""Discover technical readouts on a disposable fork of a scientific controller."""
from pathlib import Path
from collections import deque,defaultdict
from fractions import Fraction as F
from itertools import product
import json,sys
src=Path(__file__).resolve().parents[1]/'cycle-191'
sys.path.insert(0,str(src))
from revisions import build

def inventory(machine):
    tr,out=machine; todo=deque([(0,0,())]); witness={}
    while todo:
        s,y,w=todo.popleft()
        if (s,y) in witness:continue
        witness[s,y]=w
        for a,n in enumerate(tr[s]):
            todo.append((n,y^(a%2 if a<4 else 0),w+(a,)))
    return witness

def probe(m,s,w):
    for a in w:s=m[0][s][a]
    return m[1][s][1]

def evaluate(m,readout):
    tr,out=m;total=loss=0
    for n in range(1,5):
        for hist in product(range(4),repeat=n+2):
            s=y=0;wt=32**(4-n)
            for i,a in enumerate(hist):
                if i==n:s=tr[s][4]
                s=tr[s][a];y^=a%2;wt*=11 if a in (0,3) else 5
            assert readout[s]==y
            total+=wt;loss+=wt*(out[s][1]!=y)
    return str(F(loss,total)),str(F(loss,4*total))

def train(m,order=range(6)):
    # Prepared input histories have known site parity. This is the technical
    # calibration label; the code does not measure an independent payment.
    tr,out=m; seen={0:()};q=[0]
    for s in q:
        for a in range(6):
            n=tr[s][a]
            if n not in seen:seen[n]=seen[s]+(a,);q.append(n)
    rows=[(s,sum(a%2 for a in w if a<4)%2) for s,w in seen.items()]
    candidates=[()]+[(a,) for a in order]
    # Adaptive disagreement queries eliminate candidate operations; no test-case labels.
    queries=[];spent=0
    while len(candidates)>1:
        groups=[(min(sum(probe(m,s,w)==0 for w in candidates),sum(probe(m,s,w)==1 for w in candidates)),s,y) for s,y in rows]
        split,s,y=max(groups)
        if not split:break
        candidates=[w for w in candidates if probe(m,s,w)==y];queries.append(s);spent+=len(seen[s])
    return candidates,queries,spent

def main():
    machines=[([[0]*4],[[]])]+[json.loads((src/f'child-{i}.json').read_text())['machine'] for i in (1,2,3)]
    results=[]
    for i,sci in enumerate(machines):
        m=build(sci,[0,1,2,3,'pros','retro'],False);tr,out=m
        witnesses=inventory(m); candidates,queries,prep=train(m)
        valid=[w for w in candidates if all(probe(m,s,w)==y for s,y in witnesses)]
        assert valid==[(5,)] and candidates==valid
        readout=[probe(m,s,valid[0]) for s in range(len(tr))]
        # Independent state-level observer sees only currently published fields.
        groups=defaultdict(set)
        for s,y in witnesses:groups[tuple(out[s])].add(y)
        ambiguous=sum(len(g)>1 for g in groups.values())
        private=[r[:] for r in tr],[[x[0],readout[s],*x[2:]] for s,x in enumerate(out)]
        assert private[0]==tr and all(r[2:]==list(t[2:]) for r,t in zip(private[1],out))
        lost,gain=evaluate(m,readout)
        alias=next(([list(w),list(z)] for (s,y),w in witnesses.items() for (t,b),z in witnesses.items() if y!=b and out[s]==out[t]),None)
        no_retro=build(sci,[0,1,2,3,'pros'],False)
        fibres=inventory(no_retro)
        aliased=len(fibres)-len(no_retro[0])
        results.append(dict(states=len(tr),labelled_states=len(witnesses),calibration_states=queries,preparation_steps=prep,
            protocol=valid,public_profiles=len(groups),ambiguous_profiles=ambiguous,alias=alias,
            without_retro_states=len(no_retro[0]),without_retro_ambiguous_states=aliased,loss_secondary=lost,gain_all=gain))
        if i==3:Path('private-child.json').write_text(json.dumps(private)+'\n')
    print(results);Path('results.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
