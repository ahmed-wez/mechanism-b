"""Require a disagreement on the actual deployment context to reveal an override."""
from replay import m,out,trace,gain,exits,Path,json,reach
from collections import deque
def step(st,a):
    s,y=st
    return m[s][a],y^(a%2 if a<4 else 0)
def route(start,target):
    todo=deque([(start,[])]);seen={start}
    while todo:
        s,w=todo.popleft()
        if s==target:return w
        for a in range(6):
            n=step(s,a)
            if n not in seen:seen.add(n);todo.append((n,w+[a]))
    return None
def prep(e):
    s,a=e
    return s,(1-out[m[s][a]][1])^(a%2 if a<4 else 0)
def traverse(w,st,e):
    r=route(st,prep(e))
    assert r is not None
    w.extend(r+[e[1]])
    return step(prep(e),e[1])
def detected(w):return {e for e,b,y in trace(w) if b!=y}
left=set(gain);suite=[]
for e in sorted(exits):
    w=[];st=(0,0)
    for b in sorted(left-exits):
        if 0 in reach(b[0]):st=traverse(w,st,b)
    st=traverse(w,st,e)
    for b in sorted(left-exits):
        if route(st,prep(b)) is not None:st=traverse(w,st,b)
    suite.append(w);left-=detected(w)
assert not left and set.union(*(detected(w) for w in suite))==set(gain)
for e in exits:assert sum(e in detected(w) for w in suite)==1
base=json.loads(Path('suites.json').read_text())['3']['lives']
res=dict(suite=suite,inputs=sum(map(len,suite)),lengths=list(map(len,suite)),
    unconditional_suite_detects=len(set.union(*(detected(w) for w in base))),
    gain_sites=len(gain),cut_size=len(exits))
print({k:v for k,v in res.items() if k!='suite'})
Path('conditional.json').write_text(json.dumps(res)+'\n')
