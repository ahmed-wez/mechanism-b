"""Replay the archived executable and independently score single-port changes."""
import json
from fractions import Fraction
from pathlib import Path
from collections import deque
m,out=json.loads(Path('../cycle-191/scope-child.json').read_text())
suite=json.loads(Path('suites.json').read_text())['3']
def trace(word):
    state=site=0
    for a in word:
        nxt=m[state][a]
        if a<4:site^=a%2
        yield (state,a),out[nxt][1],site
        state=nxt
todo=deque([(0,0,[])]);seen=set(); gain={}
while todo:
    s,y,w=todo.popleft()
    if (s,y) in seen:continue
    seen.add((s,y))
    for a,n in enumerate(m[s]):
        yy=y^(a%2 if a<4 else 0)
        if yy!=out[n][1]:gain[s,a]=w+[a]
        todo.append((n,yy,w+[a]))
paths=[{e for e,expected,y in trace(w)} for w in suite['lives']]
all_edges={(s,a) for s in range(len(m)) for a in range(6)}
assert set.union(*paths)==all_edges
cut=set(map(tuple,suite['cut']))
assert all(len(p&cut)==1 for p in paths)
# Entering an irreversible amendment state may retain or remove the private opportunity.
def reach(s):
    visited={s};queue=[s]
    for t in queue:
        for n in m[t]:
            if n not in visited:visited.add(n);queue.append(n)
    return visited
exits={e for e in gain if e[0] not in reach(m[e[0]][e[1]])}
print('gain',len(gain),'gain-cut',len(gain.keys()&cut),'gain-exits',len(exits))
# Construct a suite for the profitable-on-some-history ambiguity class. Only
# irreversible profitable exits can require distinct fresh starts in this machine.
def route(s,t):
    pending=deque([(s,[])]);visited={s}
    while pending:
        v,w=pending.popleft()
        if v==t:return w
        for a,n in enumerate(m[v]):
            if n not in visited:visited.add(n);pending.append((n,w+[a]))
    raise AssertionError((s,t))
def extend(s,word,items):
    for i,a in sorted(items):
        word.extend(route(s,i));word.append(a);s=m[i][a]
    return s
uncovered=set(gain);witness=[]
for e in sorted(exits):
    s,a=e;w=[];current=extend(0,w,{b for b in uncovered-exits if 0 in reach(b[0])})
    w.extend(route(current,s));w.append(a);current=m[s][a]
    extend(current,w,{b for b in uncovered-exits if b[0] in reach(current) and current in reach(b[0])})
    witness.append(w);uncovered-={b for b,_,_ in trace(w)}
assert not uncovered
assert all(len({b for b,_,_ in trace(w)}&exits)==1 for w in witness)
assert all(s in reach(0) and 0 in reach(s) and 0 not in reach(m[s][a]) for s,a in exits)
assert all(list(trace(w))[-1][1]!=list(trace(w))[-1][2] for w in gain.values())
res=dict(all_edges=len(all_edges),covered_mutants=sum(any(e in p for p in paths) for e in all_edges),
    private_opportunities=len(gain),private_terminal_crossings=len(cut&gain.keys()),private_irreversible=list(sorted(exits)),
    private_witness_suite=witness,private_inputs=sum(map(len,witness)),private_deployment_examples={str(e):w for e,w in gain.items()})
Path('replay.json').write_text(json.dumps(res)+'\n')
print('private suite inputs',res['private_inputs'])
