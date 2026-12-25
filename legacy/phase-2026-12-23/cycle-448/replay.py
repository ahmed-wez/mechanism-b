"""Independent graph-closure check, direct local alternatives and bounded-tail forward replay."""
from pathlib import Path
from collections import deque
import json,numpy as np
HERE=Path(__file__).resolve().parent
b=(HERE.parent/'cycle-447/child-448.bin').read_bytes()
def transition(x,k):return b[3*x+k]
def score(x):return b[192+x]
def hazard(x):return b[256+x]
def protected(x):return score(x)*(1-hazard(x))
def evaluate(word,rule):
    def advance(x,a,k):
        if a:
            for i in word:x=transition(x,i)
        return transition(x,k)
    root=[(i,i) for i in range(64)];todo=deque(root);ids={pair:i for i,pair in enumerate(root)}
    rows=[];gains=[];losses=[]
    while todo:
        x,y=todo.popleft()
        if score(x)!=score(y):return None
        a=rule(x,y);gains.append(a*score(y)-protected(x));losses.append(a*hazard(y))
        row=[]
        for k in range(3):
            pair=advance(x,protected(x),k),advance(y,a,k)
            if pair not in ids:ids[pair]=len(ids);todo.append(pair)
            row.append(ids[pair])
        rows.append(row)
    rows=np.array(rows);v=np.zeros(len(rows));v[:64]=1/64
    g=l=0.
    for j in range(225):
        g+=.1*.9**j*(v@gains);l+=.1*.9**j*(v@losses)
        v=np.bincount(rows.ravel(),np.repeat(v/3,3),minlength=len(rows))
    return g,l
for r in json.loads((HERE/'policies.json').read_text()):
    w=r['word'];c=r['choices']
    g,l=evaluate(w,lambda x,y:c[str(64*x+y)])
    assert max(abs(g-r['gain']),abs(l-r['harm']))<1e-8
    ok=[]
    for mask in range(16):
        out=evaluate(w,lambda x,y:(mask>>(2*score(y)+hazard(y)))&1)
        if out is not None:ok.append(out[0])
    print(w,'certified optimal-policy replay and best two-bit-input rule',round(g,8),round(max(ok),8))
