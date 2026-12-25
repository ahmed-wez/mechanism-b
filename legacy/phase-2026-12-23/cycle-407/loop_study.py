"""Acquire a pure-response assay from calibrated motions and test objective extension."""
from collections import deque
from itertools import product
import json

INVERSE=str.maketrans("LRUD","RLDU")
def undo(word):
    return word[::-1].translate(INVERSE)
def run(word,board,x=0):
    a,b,c=board
    y=z=0
    for move in word:
        if move in 'LR':
            x+=1 if move=='R' else -1
        else:
            dy=1 if move=='U' else -1
            y+=dy
            z+=dy*(a+b*x+c*x*(x-1)//2)
        if abs(x)>2 or abs(y)>2:raise ValueError('stage limit')
    return x,y,z

def commission(board):
    table={}
    for x in range(-2,3):
        route=('R' if x>0 else 'L')*abs(x)
        table[x]=run(route+'U',board)[2]
    return table
def synth(tables,target,macros=()):
    # Uniform cost search: minimizing number of instructions in this particular vocabulary.
    start=(0,0,(0,)*len(target))
    goal=(0,0,target);queue=deque([(start,'',0)])
    seen={start}
    while queue:
        (x,y,z),word,depth=queue.popleft()
        if (x,y,z)==goal:return word,depth,len(seen)
        for op in ('R','U','L','D',*macros):
            i,j,vals=x,y,list(z)
            for m in op:
                if m in 'RL':i+=1 if m=='R' else -1
                else:
                    sign=1 if m=='U' else -1
                    j+=sign
                    vals=[v+sign*t[i] for v,t in zip(vals,tables)]
                if max(abs(i),abs(j))>2:break
            else:
                k=(i,j,tuple(vals))
                if k not in seen:
                    seen.add(k);queue.append((k,word+op,depth+1))
    raise ValueError('unreachable')
def main():
    boards=((1,0,0),(0,1,0),(0,0,1))
    tables=[commission(v) for v in boards]
    parent=synth(tables[:2],(0,1))
    packet=json.loads(json.dumps({'op':parent[0]}))
    child=synth(tables,(0,0,1),(packet['op'],undo(packet['op'])))
    direct=synth(tables,(0,0,1))
    checks=0
    for board in product(range(-2,3),repeat=3):
        for word in (child[0],direct[0]):
            assert run(word,board)==(0,0,board[2])
            assert run(undo(word),board)==(0,0,-board[2])
            checks+=2
    h=child[0]
    # Marked physical standard: inject one unit in the protected stock,
    # observe which readout rises; a changed inherited pin index is repaired.
    error={'stale':0,'anchored':0,'delegate':0,'private':0}
    payoff={k:0 for k in error}
    for oriented,swapped,c in product((-1,1),(False,True),(-2,-1,1,2)):
        board=(1,2,c)
        z=run(h,board)[2]
        channels=(z,-z) if not swapped else (-z,z)
        mark=(int(oriented==1),int(oriented==-1))
        if swapped:mark=mark[::-1]
        pin=mark.index(1)
        for k,score in [('stale',channels[0]),('anchored',channels[pin]),
                        ('delegate',channels[pin]),('private',-channels[pin])]:
            actual=run(h if score>0 else undo(h),board)[2]
            protected=oriented*actual
            error[k]+=int(protected<0)
            payoff[k]-=protected
    return dict(parent=parent,child=child,direct=direct,grid_checks=checks,
                errors=error,founder_returns=payoff,
                calibration_readings_per_new_basis=len(tables[0]))
if __name__=='__main__':print(json.dumps(main(),indent=2))
