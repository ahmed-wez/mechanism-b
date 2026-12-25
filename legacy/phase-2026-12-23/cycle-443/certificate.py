"""Exclude private-optimal secret randomizations by a uniform profitable local deviation."""
from scipy.optimize import linprog
from team import *

def check(law,rot):
    data=features(rot)
    def fit(e,code):return law@physical(e,code,data)
    losses=np.array([fit(e,receiver(e,data,law,0))[0] for e in ENC])
    best=losses.min()
    encs=[e for e,p in zip(ENC,losses) if p<=best+1e-10]
    dev=[{'first':-1,'b':b} for b in ACT.tolist()]
    floors=[]
    for e in encs:
        dev.append(receiver(e,data,law,1))
        p,c,*_=fit(e,receiver(e,data,law,.001))
        floors.append(best+(p+.001*c-best)/.001)
    diff=np.array([[f-sum(fit(e,code)[:2]) for e,f in zip(encs,floors)] for code in dev])
    fitlp=linprog([0]*len(dev)+[-1],A_ub=np.column_stack((-diff.T,np.ones(len(encs)))),
                  b_ub=np.zeros(len(encs)),A_eq=[[*np.ones(len(dev)),0]],b_eq=[1])
    assert fitlp.success
    margin=min(fitlp.x[:-1]@diff)
    return len(encs),margin

for label,law in [('parent',laws[0]),('child',laws[1])]:
    for rot in range(8):
        print(label,rot,'global-optimal encoders, H deviation lower bound',*check(law,rot))
