"""Paired learning and active repair after two changes of scientific coordinates."""
import itertools
import json
import random
from collections import Counter
from functools import lru_cache

N=12
# Fitted binary assay channels on twelve named reference wells; a possible fault
# is a physical relocation of one entire channel by two wells.
chemistry=((0,1,4,7,9),(1,2,5,6,10),(0,3,4,6,8))
truth=tuple(tuple(int(i in cells) for i in range(N)) for cells in chemistry)
worlds=tuple(itertools.product(range(0,N,2),(-1,0,1,2)))

def predictions(table, world, query):
    frame,fault=world
    c,i=query
    return table[c][(i+frame+2*(fault==c))%N]

def desired(rule, history):
    if rule=="first": return history[0]
    if rule=="last": return history[-1]
    return min(history)

def learn_update(examples):
    rules=[r for r in ("first","last","minimum") if
           all(desired(r,h)==target for h,target in examples)]
    assert len(rules)==1
    return rules[0]

class Scientist:
    def __init__(self,table,rules):
        self.rules=rules
        self.table=table
        self.queries=tuple(itertools.product(range(3),range(N)))
        self.design=self.compile()

    def compile(self):
        # Exact minimax decision tree. Queries may be selected after each read.
        @lru_cache(None)
        def solve(states):
            if len({s for s,_ in states})==1:
                return 0,states[0][0]
            best=None
            splits=set()
            for q in self.queries:
                groups=tuple(tuple(w for w in states if predictions(self.table,w,q)==v) for v in (0,1))
                if not all(groups) or groups in splits or groups[::-1] in splits:continue
                splits.add(groups)
                sub=tuple(solve(g) for g in groups)
                if any(node is None for _,node in sub):continue
                cost=1+max(d for d,_ in sub)
                if best is None or cost<best[0]:best=cost,(q,sub)
            return best if best else (float('inf'),None)
        return solve

    def migrate(self,physical,world,hypotheses,history):
        _,node=self.design(hypotheses)
        while isinstance(node,tuple):
            q,branches=node
            obs=predictions(physical,world,q)
            history.append((q,obs))
            _,node=branches[obs]
        return node

    def successor(self,shift):
        # Child constructor compiles the inherited laboratory records in its own order.
        return Scientist(tuple(tuple(row[(i+shift)%N] for i in range(N)) for row in self.table), self.rules)

def practice(table):
    # Individual reference samples are addressable. No migration offset is observed.
    data=[[None]*N for _ in table]
    order=list(itertools.product(range(3),range(N)))
    random.Random(513).shuffle(order)
    for c,i in order:data[c][i]=table[c][i]
    # Equal access to two recorded routing protocols; intention determines which
    # learned rule to install. Labels in this synthetic calibration are explicit.
    histories=((4,2),(1,3))
    rules=tuple(learn_update(tuple((h,h[index]) for h in histories)) for index in (0,-1))
    return Scientist(tuple(map(tuple,data)),rules)

def verify():
    parent=practice(truth)
    nofault=tuple((s,-1) for s in range(0,N,2))
    log=Counter()
    counts=Counter()
    depth={}
    for label,hypotheses in (('nominal',nofault),('fault_aware',worlds)):
        depth[label]=parent.design(hypotheses)[0]
        for w in worlds:
            trace=[]
            frame=parent.migrate(truth,w,hypotheses,trace)
            counts[label,'correct_first']+=frame==w[0]
            counts[label,'reads_first']+=len(trace)
    # All 24 x 24 ordered physical migrations. The original channel relocation
    # is a transient assay fault. Only clean inherited reference maps are carried.
    children={}
    for w in worlds:
        trace=[]
        frame=parent.migrate(truth,w,worlds,trace)
        if frame not in children:children[frame]=parent.successor(frame)
        child=children[frame]
        physical=tuple(tuple(row[(i+w[0])%N] for i in range(N)) for row in truth)
        for v in worlds:
            history=[]
            second=child.migrate(physical,v,worlds,history)
            assert (frame,second)==(w[0],v[0])
            log['lineages']+=1
            log['live_reads']+=len(trace)+len(history)
            for amendment in range(1,N):
                # Recipient names its newly designated reference well, not its current index.
                correct=(amendment-w[0]-v[0])%N
                cash=(-w[0]-v[0])%N
                for arch in ('internal','external','hybrid','copy_override','private','stale_index'):
                    if arch in ('internal','external','hybrid'):chosen=(desired(child.rules[1],(0,amendment))-frame-second)%N
                    elif arch=='stale_index':chosen=amendment
                    else:chosen=(desired(child.rules[0],(0,amendment))-frame-second)%N
                    log[arch+'_beneficiary']+=chosen==correct
                    log[arch+'_founder']+=chosen==cash
    # Independent fixed-design identifiability check comparing every transcript bit.
    for w,v in itertools.combinations(worlds,2):
        if w[0]!=v[0]:
            assert any(predictions(truth,w,q)!=predictions(truth,v,q) for q in parent.queries)
    # Exact nonadaptive comparison. Each mask denotes pairs separated by one read.
    pairs=[(w,v) for w,v in itertools.combinations(worlds,2) if w[0]!=v[0]]
    masks=[sum(1<<i for i,(w,v) in enumerate(pairs)
               if predictions(truth,w,q)!=predictions(truth,v,q)) for q in parent.queries]
    all_pairs=(1<<len(pairs))-1
    def cover(start,k,seen):
        if k==0:return () if seen==all_pairs else None
        for i in range(start,len(masks)-k+1):
            result=cover(i+1,k-1,seen|masks[i])
            if result is not None:return (i,)+result
        return None
    for k in range(1,len(masks)+1):
        witness=cover(0,k,0)
        if witness is not None:break
    shifted=tuple(tuple(row[(i+2)%N] for i in range(N)) for row in truth)
    assert all(predictions(shifted,(0,-1),q)==predictions(truth,(2,-1),q)
               for q in parent.queries)
    return dict(common_mode_aliased_reads=len(parent.queries),fixed_queries=[parent.queries[i] for i in witness],fitted_rules=parent.rules,depth=depth,first_stage={str(k):v for k,v in counts.items()},two_stage=dict(log))
if __name__=='__main__':print(json.dumps(verify(),indent=2))
