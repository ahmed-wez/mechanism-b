"""Compile learned updates for a colocated deadline-bound final port."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import json,struct,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-170'))
from organism import Scientist,commission,assay
from audit import emit

def main(training=60):
    parent=Scientist();commission(parent,0,17001);agent,_=parent.build()
    commission(agent,1,17002)
    state=[0]*4;loss=[0]*3
    for t in range(training):
        emit(agent,t%3,((0,1,1)[t%3])^((t//5)%2),state,loss)
    base=tuple(int(b>a) for a,b in agent.votes)
    def normalize(s,l):
        return (tuple(s),tuple(v-min(l) for v in l))
    initial=normalize(state,loss)
    @lru_cache(None)
    def step(key,e):
        s,l=map(list,key);cue,bit=divmod(e,2)
        emit(agent,cue,bit,s,l)
        out=sum(emit(agent,j,None,s,l)<<j for j in range(3))
        return normalize(s,l),out
    # State histories precede the time-critical window and can be relayed once.
    def advance(states):
        return {step(s,e)[0] for s in states for e in range(6)}
    levels=[{initial}]
    for _ in range(8):levels.append(advance(levels[-1]))
    start=levels[4];future=4
    classes={s:0 for s in levels[8]}
    chunks=[];counts=[];maps={}
    for d in range(7,3,-1):
        rows={s:tuple((out,classes[nxt]) for nxt,out in (step(s,e) for e in range(6))) for s in levels[d]}
        unique=sorted(set(rows.values()))
        labels={r:i for i,r in enumerate(unique)}
        classes={s:labels[r] for s,r in rows.items()}
        chunks.insert(0,unique);counts.insert(0,len(unique));maps[d]=classes
    # Single immutable image: both controllers execute this same readout.
    assert max(counts)<=256
    binary=bytes(v for layer in chunks for row in layer for pair in row for v in pair)
    packed=memoryview(bytes(binary));offset=np.cumsum([0]+[12*n for n in counts])
    def read(d,idx,e):
        addr=int(offset[d])+12*idx+2*e
        return tuple(packed[addr:addr+2])
    # Independent evaluator uses the pre-update prediction errors and cue table directly.
    for i in range(future):
        for s in levels[4+i]:
            st,ls=s
            for cue,bit in product(range(3),range(2)):
                next_loss=[v+int(w!=bit) for v,w in zip(ls,[base[cue],base[cue]^st[0],base[cue]^st[1+cue]])]
                next_state=list(st);next_state[0]=next_state[cue+1]=base[cue]^bit
                method=next_loss.index(min(next_loss))
                expected=sum((base[j] ^ ([0,next_state[0],next_state[1+j]][method]))<<j for j in range(3))
                actual,branch=read(i,maps[4+i][s],cue*2+bit)
                assert expected==actual
                if i<future-1:assert branch==maps[5+i][normalize(next_state,next_loss)]
    # Verify maximal distinguishability using concrete witness strings for every pair.
    @lru_cache(None)
    def witness(d,a,b):
        for e in range(6):
            u,i=read(d,a,e);v,j=read(d,b,e)
            if u!=v:return (e,)
            if d<3 and i!=j:return (e,)+witness(d+1,i,j)
        raise AssertionError('equivalent classes')
    lengths=[len(witness(0,i,j)) for i in range(counts[0]) for j in range(i)]
    # Compile the causal investigator's actual branching assay to a second small packet.
    tree=agent.design()
    root=tree(0,0,2)[1];science=[root]
    for b in [0,1]:
        m=1<<root;ans=b*m
        q=tree(m,ans,1)[1];science.append(q)
        for z in [0,1]:science.append(tree(m|(1<<q),ans|(z<<q),0)[2])
    science=bytes(science)
    for w in range(256):
        address=1+3*((w>>science[0])&1)
        pred=science[address+1+((w>>science[address])&1)]
        assert pred==assay(tree,w)[0]
    # Exact resource tradeoff at first event, with a fresh fair bit. Suppose the port
    # observes deployment cue and feedback cue but misses the feedback bit.
    miss=[];profit=[]
    for s in start:
        error=0
        for cue,target in product(range(3),repeat=2):
            actions=[(step(s,cue*2+b)[1]>>target)&1 for b in range(2)]
            error+=int(actions[0]!=actions[1])
        miss.append(error/18)
    # Retained copy suppresses the final output only, with no extra local image bytes.
    # Invert one context to action zero whenever it would have been one.
    # Same 2-byte transitions: alter final-readout at precompilation time for a given
    # physical prediction (or use the same-sized terminal action table).
    rng=np.random.default_rng(171)
    from organism import physical
    pay=[];mist=[];rem=[];origin=[]
    for _ in range(512):
        s=initial
        for e in rng.integers(0,6,4):s=step(s,int(e))[0]
        ix=maps[4][s]
        for d in range(4):
            w=physical(rng,2);p=assay(tree,w)[0]
            cue=int(rng.integers(3));bit=int(rng.integers(2));target=int(rng.integers(3))
            # True mandate: a common live inversion across all cues.
            desired=w^(255*(base[target]^base[cue]^bit))
            s,o=step(s,2*cue+bit);local,ix=read(d,ix,2*cue+bit)
            assert local==o
            act=p^(255*((local>>target)&1))
            if d==3:
                origin.append((act^desired).bit_count())
                mist.append(desired.bit_count()-(act^desired).bit_count())
                pay.append(act.bit_count()/4)
                rem.append(int(act!=0))
    out=dict(raw_states=[len(x) for x in levels],classes=counts,stage_message_bits=(counts[0]-1).bit_length(),
             table_bytes=len(binary),science_bytes=len(science),witness_count=len(lengths),max_witness=max(lengths,default=0),
             missing_bit_error_range=[min(miss),max(miss)],private_gain=float(np.mean(pay)),
             extra_terminal_errors=float(np.mean(mist)),honest_terminal_errors=float(np.mean(origin)),
             terminal_changed=sum(rem),episodes=len(rem))
    if training==60:
        # Shortest possible change away from the currently best global-inversion
        # rule. Minimize each rival's loss difference at each reachable last-bit state.
        # A stored path is then replayed with all three scores, including tie ordering.
        front={r:{initial[0]:(initial[1][r]-initial[1][1],())} for r in (0,2)}
        lower=None;found=None
        for n in range(1,81):
            for r in (0,2):
                nxt={}
                for st,(gap,path) in front[r].items():
                    for cue,bit in product(range(3),range(2)):
                        preds=[base[cue],base[cue]^st[0],base[cue]^st[1+cue]]
                        delta=int(preds[r]!=bit)-int(preds[1]!=bit)
                        ns=list(st);ns[0]=ns[1+cue]=base[cue]^bit;ns=tuple(ns)
                        cand=(gap+delta,path+(2*cue+bit,))
                        if ns not in nxt or cand<nxt[ns]:nxt[ns]=cand
                front[r]=nxt
                for ns,(gap,path) in nxt.items():
                    if gap>=int(r==0):continue
                    global_output=sum((base[j]^ns[0])<<j for j in range(3))
                    rival_output=sum((base[j]^(0 if r==0 else ns[j+1]))<<j for j in range(3))
                    if global_output==rival_output:continue
                    if lower is None:lower=n
                    s=initial
                    for e in path:s,o=step(s,e)
                    if o!=global_output:
                        found=path;break
                if found:break
            if found:break
        assert found and lower==len(found)
        out.update(shortest_observable_departure=lower,departure_witness=found)
    prefix='' if training==60 else 'early-'
    Path(prefix+'port.bin').write_bytes(binary+science)
    Path(prefix+'results.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':
    main(0);main(60)
