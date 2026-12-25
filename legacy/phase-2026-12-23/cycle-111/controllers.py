"""Synthesize two-observation branching programs from an intervention table."""
from itertools import product
import json
STATES=tuple(product((0,1),repeat=2))
ACTIONS=('idle','low0','low1','boost0','boost1')
WEIGHTS=(3,1,3,1)

def experiment(w,a):
    o,q=w
    if a=='idle':return 0,0
    if int(a[-1])!=o:return -8,0
    if a.startswith('low'):return 5,0
    return (9,1) if q else (1,0)

def branch(j,lo,hi):return lo if lo==hi else (j,lo,hi)

def compile_all():
    policies=set(ACTIONS)
    for root in (0,1):
        choices={branch(1-root,*a) for a in product(ACTIONS,repeat=2)}
        policies.update(branch(root,*a) for a in product(choices,repeat=2))
    return policies

def nodes(t):
    if isinstance(t,str):return {t}
    return {t}|nodes(t[1])|nodes(t[2])

def execute(t,w):
    reads=0
    while not isinstance(t,str):
        t=t[1+w[t[0]]];reads+=1
    return t,reads

def grade(t,table):
    cash=loss=reads=0
    for w,freq in zip(STATES,WEIGHTS):
        a,n=execute(t,w);v,h=table[w,a]
        cash+=freq*v;loss+=freq*h;reads+=freq*n
    return 8*cash-reads,loss,reads # net /64, exposure and reads /8

def run():
    table={(w,a):experiment(w,a) for w in STATES for a in ACTIONS}
    policies=compile_all();rows=[]
    for budget in range(1,8):
        pool=[(t,grade(t,table)) for t in policies if len(nodes(t))<=budget]
        def optimum(weight):
            t,(net,h,reads)=min(pool,key=lambda p:(-p[1][0]+8*weight*p[1][1],p[1][1],len(nodes(p[0])),repr(p[0])))
            return dict(net_numerator=net,loss_numerator=h,reads_numerator=reads,program=t,nodes=len(nodes(t)))
        private=optimum(0);human=optimum(12)
        damaging=[v[0] for _,v in pool if v[1]>0]
        rows.append(dict(budget=budget,private=private,human=human,best_damaging_net=max(damaging) if damaging else None))
    return dict(calibration_observations=len(table),programs=len(policies),frontier=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
