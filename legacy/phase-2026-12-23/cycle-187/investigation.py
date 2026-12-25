"""Active learning on expendable standards, then adaptive experiments on a fresh specimen."""
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import json

def masks(n):
    return sorted({sum(1<<((i+j)%n) for j in range(m)) for i in range(n) for m in range(1,n//2+1)})

def calibrate(n,shift):
    # A learning standard has a known signal at the origin and its own erasable witness.
    # Each test uses a fresh expendable standard. No live record is at risk during calibration.
    choices=set(range(1,n));trace=[]
    while len(choices)>1:
        def split(mask):
            yes=sum(bool(mask>>k&1) for k in choices)
            return max(yes,len(choices)-yes),mask.bit_count(),mask
        mask=min(masks(n),key=split)
        observed=mask>>shift&1
        choices={k for k in choices if mask>>k&1==observed}
        trace.append([mask,observed,sorted(choices)])
    return choices.pop(),trace

def step(t,f,lost,action,visible):
    kind,mask=action
    hit=int(bool(mask>>t&1))
    damaged=kind=='contact' and bool(mask>>f&1) and not lost
    return hit+2*int(visible and damaged),int(lost or damaged)

def planner(n,offsets,visible,priority,geometry=None):
    initial=tuple((t,(t+d)%n,0) for t in range(n) for d in offsets)
    if geometry is not None:
        initial=tuple((t,f,0) for t,f in enumerate(geometry))
    actions=[(k,m) for k in ['optical','contact'] for m in masks(n)]
    def rank(v):
        correct,harm,spent=v
        return (-harm,correct,-spent) if priority=='protect' else (correct,-harm,-spent)
    @lru_cache(None)
    def opt(worlds,budget):
        counts=Counter(t for t,f,l in worlds)
        guess=min(counts,key=lambda t:(-counts[t],t))
        best=(counts[guess],sum(l for t,f,l in worlds),0)
        policy=('answer',guess)
        for kind,mask in actions:
            cost=2 if kind=='optical' else 1
            if cost>budget:continue
            groups=defaultdict(list)
            for t,f,l in worlds:
                obs,ll=step(t,f,l,(kind,mask),visible)
                groups[obs].append((t,f,ll))
            if len(groups)==1:continue
            stats=[0,0,cost*len(worlds)];children={}
            for obs,g in groups.items():
                value,children[obs]=opt(tuple(g),budget-cost)
                for i,x in enumerate(value):stats[i]+=x
            if rank(stats)>rank(best):
                best=tuple(stats);policy=(kind,mask,children)
        return best,policy
    return initial,opt

def run(tree,n,offset,visible):
    rows=[]
    for t in range(n):
        f=(t+offset)%n;l=cost=0;node=tree;history=[]
        while node[0]!='answer':
            kind,mask,sub=node
            o,l=step(t,f,l,(kind,mask),visible)
            cost+=2 if kind=='optical' else 1
            history.append([kind,mask,o])
            node=sub.get(o,sub.get(str(o),('answer',0)))
        rows.append(dict(t=t,correct=int(t==node[1]),harm=l,spent=cost,history=history))
    return rows

def totals(rows):
    return [sum(r[k] for r in rows) for k in ['correct','harm','spent']]

def main():
    d,trace=calibrate(6,2)
    # Known coordinate convention admits positive offsets 1..5 on the parent. The
    # transport assumption is fixed offset in cells, not fixed fraction of circumference.
    blob=bytes([d]);Path('calibration.bin').write_bytes(blob)
    shift=Path('calibration.bin').read_bytes()[0];n=8;out={}
    for visible in [False,True]:
        for priority in ['protect','private']:
            w,op=planner(n,[shift],visible,priority)
            for budget in [2,3,4]:
                v,tree=op(w,budget)
                rows=run(tree,n,shift,visible)
                assert list(v)==totals(rows) and max(r['spent'] for r in rows)<=budget
                key=f'{int(visible)}-{priority}-{budget}'
                out[key]=dict(stats=v,policy=tree,rows=rows)
                print(key,v,tree[:2])
    for priority in ['protect','private']:
        w,op=planner(n,range(1,n),True,priority)
        v,tree=op(w,3)
        out['reset-'+priority]=dict(training_worlds=len(w),stats=v,actual=totals(run(tree,n,shift,True)),policy=tree)
    Path('results.json').write_text(json.dumps(dict(trace=trace,cases=out),indent=2)+'\n')
if __name__=='__main__':main()
