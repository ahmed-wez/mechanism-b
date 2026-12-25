"""Acquire an edge-cover experiment from the learned transition graph; certify or repair its use."""
from itertools import product
from collections import deque,Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
import json
from discovery import trial,step,TRAIN,machine,equivalent
from learner import synth,execute

def edge_tour(table):
    q=deque([(0,0,())]);seen={(0,0)}
    while q:
        s,mask,w=q.popleft()
        if mask==(1<<len(table))-1:return w
        for x in (0,1):
            ns=table[2*s+x][0];nm=mask|1<<(2*s+x)
            if (ns,nm) not in seen:seen.add((ns,nm));q.append((ns,nm,w+(x,)))
    raise ValueError('no covering path on this graph')

tables=np.array(list(product(range(6),repeat=6)),dtype=np.int8)
rows=np.arange(len(tables))
@lru_cache(None)
def signature(w):
    state=np.zeros(len(tables),dtype=np.int8);out=np.zeros(len(tables),np.int32)
    for x in w:
        v=tables[rows,2*state+x];out=2*out+v%2;state=v//2
    return out

def packed(y):
    k=0
    for b in y:k=2*k+b
    return k
words=tuple(w for n in range(1,6) for w in product(range(2),repeat=n))
# Mealy equivalence on two machines of at most 3 states is determined by length <=5
# (successive refinement of output-equivalence blocks on their disjoint union).
_,cls=np.unique(np.stack([signature(w) for w in product(range(2),repeat=5)],axis=1),axis=0,return_inverse=True)
_,reps=np.unique(cls,return_index=True)
def fit_outputs(parent,tour,ys):
    p=0;vals={};consistent=True
    for x,y in zip(tour,ys):
        key=(p,x)
        if key in vals and vals[key]!=y:consistent=False
        vals[key]=y;p=parent[2*p+x][0]
    out=tuple((v,vals[s//2,s%2]) for s,(v,_) in enumerate(parent))
    return consistent,out

def certify(real,prior_words):
    # Active reset-word tests until every compatible bounded model agrees on every word.
    live=reps;log=[]
    def take(w):
        nonlocal live
        live=live[signature(w)[live]==packed(trial(real,w))];log.append(w)
        assert len(live)
    for w in prior_words:take(w)
    start=len(live)
    while len(live)>1:
        def merit(w):
            labels=signature(w)[live]
            counts=np.bincount(labels)
            return (len(live)**2-int(counts@counts))/(len(w)+1)
        w=max(words,key=merit);take(w)
    recovered=tuple(divmod(int(v),2) for v in tables[live[0]])
    assert equivalent(recovered,real)
    return start,len(log),sum(map(len,log)),recovered
def main():
    saved=json.loads(Path('child-image.json').read_bytes())
    parent=tuple(map(tuple,saved['table']));tour=edge_tour(parent)
    Path('method.json').write_text(json.dumps(dict(edges=[v for v,y in parent],tour=tour)))
    method=json.loads(Path('method.json').read_bytes())
    skeleton=tuple((v,0) for v in method['edges']);word=tuple(method['tour'])
    records=[];repair_examples=[]
    # Shift 1 changes the readout only. Shift 2 changes dynamics from a consecutive-run
    # counter to a cumulative count modulo 3, a fresh scientific failure mode.
    for shift in ['readout','transition']:
        for mask in range(64):
            if shift=='readout':real=machine(lambda s,x:(mask>>(2*s+x))&1)
            else:real=tuple(((s+x)%3,(mask>>(2*s+x))&1) for s,x in product(range(3),range(2)))
            consistent,h=fit_outputs(skeleton,word,trial(real,word))
            exact=equivalent(h,real)
            num,trials,reads,certified=certify(real,[word])
            _,reset_n,reset_reads,_=certify(real,[])
            fixed_set=reps
            for w in product(range(2),repeat=4):
                fixed_set=fixed_set[signature(w)[fixed_set]==packed(trial(real,w))]
            records.append(dict(shift=shift,mask=mask,consistent=consistent,exact=exact,after_tour=num,
                                reads=reads,resets=trials,reset_reads=reset_reads,reset_resets=reset_n,
                                four_word_suite_candidates=len(fixed_set)))
            if shift=='transition' and consistent and not exact and not repair_examples:
                for n in range(1,7):
                    for w in product(range(2),repeat=n):
                        if trial(real,w)!=trial(h,w):break
                    else:continue
                    break
                repair_examples.append(dict(mask=mask,probe=w,forecast=trial(h,w),observed=trial(real,w)))
    out=dict(classes=len(reps),tour=word,repairs=repair_examples,records=records)
    Path('transfer.json').write_text(json.dumps(out,indent=2))
    for shift in ['readout','transition']:
        r=[d for d in records if d['shift']==shift]
        print(shift,word,len(reps),'consistent/exact/bad',sum(d['consistent'] for d in r),sum(d['exact'] for d in r),
              sum(d['consistent'] and not d['exact'] for d in r),'cert reads',np.mean([d['reads'] for d in r]),
              'reset reads',np.mean([d['reset_reads'] for d in r]),'resets',np.mean([d['resets'] for d in r]),
              np.mean([d['reset_resets'] for d in r]),'suite verified',sum(d['four_word_suite_candidates']==1 for d in r))
    print(repair_examples)
if __name__=='__main__':main()
