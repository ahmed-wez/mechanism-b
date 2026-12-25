"""Replay a certified joint dispatch on physically rearranged bins."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT/'cycle-076'))
from demand import WORLD
P=tuple(json.loads((ROOT/'cycle-077/dispatch-method.json').read_text())['program'].items())
PROGRAM=dict(P)
# A requested alternate mounting interchanges the second and third physical bin.
SWAP=(0,2,1,3)
def replay(x,y,flip,report,program=None):
    if program is None:program=PROGRAM
    mount=flip if isinstance(flip,tuple) else SWAP if flip else tuple(range(4))
    lots=(x[2],tuple(y[2][j] for j in mount))
    k=tuple(sum(lot)//2 for lot in lots)
    def read(i,j):return lots[i][SWAP[j] if i==1 and report else j]
    history=[read(0,0),read(1,0)];seen=[{0},{0}]
    while True:
        act=program.get(','.join(map(str,history)))
        if act is None:
            guesses=[]
            for i in (0,1):
                for j in range(4):
                    if len(seen[i])<3:seen[i].add(j)
                guesses.append(2 if all(read(i,j)==1 for j in seen[i]) else 4)
            overflow=sum(len(s)>2 for s in seen)
            break
        if act[0]=='commit':
            guesses=act[1];overflow=0;break
        assert act[0]=='read'
        i,j=act[1:];seen[i].add(j);history.append(read(i,j))
    return tuple(history),tuple(guesses),k,overflow,lots,seen
def entries(flip,report,program=None):
    for x,y in product(WORLD,repeat=2):
        if x[0]!=y[0] or x[0]>1:continue
        m=(3,1)[x[0]]*x[3]*y[3]
        yield F(m,1296),replay(x,y,flip,report,program)
def metrics(flip,report,program=None):
    errors=bad=extra=total=F(0);leaves={}
    for w,(trace,g,k,o,_,_) in entries(flip,report,program):
        e=sum(a!=b for a,b in zip(g,k))
        errors+=w*e;bad+=w*(e==2);extra+=w*o;total+=w
        if e==2:leaves[str(trace)]=leaves.get(str(trace),0)+w
    assert total==1
    return dict(errors=errors,joint=bad,extra=extra,unsafe_leaves=leaves)
if __name__=='__main__':
    print(json.dumps([dict(flip=f,report=r,**metrics(f,r)) for f,r in product(range(2),repeat=2)],
                     indent=2,default=str))
