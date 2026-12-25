"""Synthesize a transferable investigation with both portable and installation-specific evidence."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json
W=tuple(product(range(3),range(2)))
OPEN=2

def costs(states):
    local=sum(all((i,g) in states for g in range(2)) for i in range(3))
    remote=len({i for i,g in states})
    return F(1)+F(local,4),F(1)+F(remote,4)

def ops(states,opened):
    for phase in range(3):
        # The two readings of a blind specimen reveal their disagreement and no sign.
        yield ('pair',phase),2,opened,tuple(w for w in states if w[0]==phase)
        for sensor in (0,1):
            # Read a known loaded reusable standard. A mismatch singles out one world.
            yield ('standard',phase,sensor),1+(0 if opened else OPEN),True,tuple(
                w for w in states if w[0]==phase and w[1]!=sensor)

def synthesize(h,m):
    @lru_cache(None)
    def best(states,opened):
        l,b=costs(states);choice=(h*l+m*b,None)
        for op,fee,new_open,yes in ops(states,opened):
            if not yes or yes==states:continue
            no=tuple(w for w in states if w not in yes)
            val=fee+(len(yes)*best(yes,new_open)[0]+len(no)*best(no,new_open)[0])/len(states)
            if val<choice[0]:choice=val,op
        return choice
    return best

def execute(plan,world):
    state=W;opened=False;paid=0;trace=[]
    while True:
        _,query=plan(state,opened)
        if query is None:return paid,*costs(state),tuple(trace),state
        op,fee,new_open,yes=next(z for z in ops(state,opened) if z[0]==query)
        f,g=world;phase=op[1]
        # Physically score a blind load, or the known standard; primary and spare
        # see the same specimen and the same temporary illumination.
        def read(sensor,load):return load^int(sensor!=g and phase==f)
        if op[0]=='pair':
            outcomes={read(0,load)!=read(1,load) for load in (0,1)}
            assert len(outcomes)==1
            answer=outcomes.pop()
        else:answer=read(op[2],1)!=1
        assert answer==(world in yes)
        state=yes if answer else tuple(w for w in state if w not in yes)
        paid+=fee;opened=new_open;trace.append((query,answer))
def evaluate(h,m,plan):
    paths=[execute(plan,w) for w in W]
    fee,l,b=[sum((row[j] for row in paths),F(0))/6 for j in range(3)]
    return dict(mean_lab=fee,peak_lab=max(row[0] for row in paths),
                local=h*l,outsiders=m*b,total=fee+h*l+m*b,
                root=plan(W,False)[1],terminal_public_widths=[len({i for i,g in row[-1]}) for row in paths])
def run():
    rows=[]
    for h,m in ((0,7),(0,9),(4,12),(8,8),(12,12),(16,8),(24,12),(40,12)):
        priv=synthesize(h,0);group=synthesize(h,m)
        row=dict(h=h,m=m,private=evaluate(h,m,priv),group=evaluate(h,m,group))
        assert row['group']['total']==group(W,False)[0]
        rows.append(row)
    return rows
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
