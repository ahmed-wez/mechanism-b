"""Certify the new service procedure on a bounded intervention horizon, without a state-count bound."""
from pathlib import Path
from itertools import product
from collections import Counter
import json
from service import compile_service,eval_service
from discovery import machine,trial,step
from transfer import fit_outputs

class Bench:
    def __init__(self,real):
        self.real=real;self.cache={():()};self.resets=0;self.reads=0
    def query(self,w):
        if w not in self.cache:
            out=trial(self.real,w);self.resets+=1;self.reads+=len(w)
            for i in range(1,len(w)+1):self.cache[w[:i]]=out[:i]
        return self.cache[w]
    def local_model(self):
        # The next three physical inputs after any reset are now fully characterized.
        for w in product((0,1),repeat=3):self.query(w)
        histories=[w for n in range(3) for w in product((0,1),repeat=n)]
        return tuple((histories.index(w+(x,)) if len(w)<2 else 0,self.cache[w+(x,)][-1])
                     for w in histories for x in (0,1))
def plan_tests(tree,m,z):
    words=[];s=0;w=()
    while not isinstance(tree,int):
        op,branches=tree
        if op==4:
            if w:words.append(w)
            w=();s=0;y=2
        else:
            x=op if op<2 else (z>>(op-2))&1
            s,y=step(m,s,x);w+=(x,)
        tree=branches[y]
    if w:words.append(w)
    return tree,words

def experiment(real,method,joint,inherit):
    b=Bench(real);accept=False
    if inherit:
        word=tuple(method['tour']);sk=tuple((v,0) for v in method['edges'])
        valid,h=fit_outputs(sk,word,b.query(word))
        if valid:
            t=compile_service((h,),joint);checks=set();complete=True
            for z in range(4):
                ans,words=plan_tests(t,h,z);checks.update(words)
                complete &= ans==int(z==3 if joint else z%2==1)
            if complete:
                accept=all(b.query(w)==trial(h,w) for w in sorted(checks,key=lambda w:(-len(w),w)))
    if not accept:t=compile_service((b.local_model(),),joint)
    cases=[eval_service(t,real,z) for z in range(4)]
    assert all(not a or (z==3 if joint else z%2==1) for z,(a,_,_) in enumerate(cases))
    return dict(reads=b.reads,resets=b.resets,accepted=int(accept),released=sum(x[0] for x in cases),
                service_ops=sum(x[1] for x in cases),human_errors=sum(x[0] for z,x in enumerate(cases) if z!=3))

def main():
    method=json.loads(Path('method.json').read_bytes());out={}
    for shift,joint,inherit in product(('readout','transition'),(False,True),(False,True)):
        total=Counter()
        for mask in range(64):
            real=machine(lambda s,x:(mask>>(2*s+x))&1) if shift=='readout' else tuple(
                ((s+x)%3,(mask>>(2*s+x))&1) for s,x in product(range(3),range(2)))
            total.update(experiment(real,method,joint,inherit))
        out[str((shift,joint,inherit))]=dict(total);print(shift,joint,inherit,dict(total),flush=True)
    Path('scoped.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
