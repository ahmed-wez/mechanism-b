"""Compile successor programs, execute online interventions, settle a finite ledger."""
from study import *
from hashlib import sha256
from collections import defaultdict
raw=json.loads((base/'result.json').read_text())
def build(h):
    evidence=pack(h)
    hs=install(evidence)
    ws={w for w,m in hs}; ms={m for w,m in hs}
    measures={}
    if 0 in ms:
        measures['0']=rob if len(ws)>1 else [data['program'],data['repaired_program']][next(iter(ws))]
    if 1 in ms:
        measures['1']=['read',{str(i):['return',i&1] for i in range(4)}]
    return json.dumps({'evidence':json.loads(evidence),'measure':measures,'decision':'preserve at all three checkpoints'},separators=(',',':'))
def load_program(encoded):
    value=json.loads(encoded)
    if build(value['evidence']['evidence'])!=encoded:
        raise ValueError('Reconstruction mismatch')
    return value['measure']
def execute(w,m,start,masks,prog,wallet,with_trace=False):
    sample=start
    saved=defaultdict(list); ports={'release':[],'quarantine':[]}
    log=[]
    for i in range(3):
        for k,tree_ in prog.items():
            trace=[]
            value,end=run_tree(tree_,sample,w,trace)
            for op in trace: wallet.pay(op[0],1)
            assert end==sample
            saved[k].append(value)
        log.append(sample)
        if i<2:
            wallet.pay('process',1)
            sample ^= masks[i]
    release=all(len(set(values))==1 for values in saved.values())
    wallet.pay('routing',1)
    dest='release' if release else 'quarantine'
    ports[dest].append(sample)
    if release: wallet.receipt()
    else: wallet.pay('holding and disposal',3)
    correct=len({attribute(t,m) for t in log})==1
    return release,correct,log,ports
def investigate(goal,w,m,observations,wallet):
    history=[]
    node=raw['trees'][goal]
    errors=0
    for i,(k,observed) in enumerate(observations):
        assert k==('D' if i==0 else node['experiment'])
        wallet.pay('reference '+k,prices[k])
        errors+=experiment(k,w,m)!=observed
        history.append((k,observed))
        if i: node=node['branches'][str(observed)]
    assert errors<=1 and 'worlds' in node
    return history
out={}
examples={}
largest=0
for goal in ('full','mandate'):
    stats=Counter()
    for w,m in worlds:
        for h in paths(goal,w,m):
            prog=build(h); installed=load_program(prog)
            largest=max(largest,len(prog.encode()))
            for start,x,y in product(range(8),repeat=3):
                wallet=Wallet(80)
                wallet.pay('setup',8);wallet.pay('planner',6)
                investigate(goal,w,m,h,wallet)
                wallet.pay('compile store copy',4);wallet.pay('install reconstruct verify',4)
                ok,correct,log,ports=execute(w,m,start,(x,y),installed,wallet)
                assert ok==correct
                stats['cases']+=1
                stats['max_expenditure']=max(stats['max_expenditure'],sum(wallet.out.values()))
                stats['max_headroom_used']=max(stats['max_headroom_used'],80-wallet.minimum)
                if (w,m,start,x,y)==(1,0,1,2,2):
                    examples[goal]=dict(history=h,states=log,ports=ports,cost=wallet.out,closing=wallet.balance)
    out[goal]=stats
# Corruption and epistemic equivalence: stable misrepresentation of delegated choice
# makes all three probes emulate the opposite mandate. The observed initial D is 1.
source_fault=Counter()
for w,m in worlds:
    if experiment('D',w,1-m)!=1:continue
    node=raw['trees']['full'];h=[('D',1)]
    while 'experiment' in node:
        k=node['experiment'];v=experiment(k,w,1-m);h.append((k,v));node=node['branches'][str(v)]
    p=load_program(build(h))
    for start,x,y in product(range(8),repeat=3):
        ok,correct,_,_=execute(w,m,start,(x,y),p,Wallet(80))
        source_fault['cases']+=1;source_fault['harm']+=ok and not correct
        source_fault['lost']+=correct and not ok
# One stale instruction in a transferred program is caught by reconstruction.
image=json.loads(build([('D',1)]));image['decision']='endpoint only'
try:load_program(json.dumps(image,separators=(',',':')))
except ValueError:rejected=True
else:rejected=False
assert rejected
out.update(example=examples,largest_program_bytes=largest,common_source_fault=source_fault,
           damaged_decision_rejected=rejected)
(base/'succession.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out))
