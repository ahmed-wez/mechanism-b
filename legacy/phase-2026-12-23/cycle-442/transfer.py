"""Read the scientific posterior; construct and replay a controller on a new specimen."""
from functools import cache
from itertools import product
import numpy as np
import json
from discovery import signal,safe,candidates
from access import HERE

def build(prior,v,n):
    s=np.array([-1,1]*3);m=np.repeat(candidates,2)
    weights=np.repeat(prior,2)/2
    live={d:np.where(m==0,(1+safe)/2,np.where(m*s==d,1.,safe)) for d in (-1,1)}
    policy={}
    @cache
    def plan(pos,neg,ones):
        tick=pos+neg
        logs=live[1]**pos*live[-1]**neg*np.where(s==1,signal,1-signal)**ones*np.where(s==-1,signal,1-signal)**(tick-ones)
        w=weights*logs;w/=w.sum()
        guess=int(w[s==1].sum()>=.5)*2-1
        val=v-w[s!=guess].sum();action=0;death=0
        if tick<n:
            for d in (1,-1):
                lost=w*(1-live[d]);dg=1 if lost[s==1].sum()>=lost[s==-1].sum() else -1
                score=-lost[s!=dg].sum()
                for y in (-1,1):
                    prob=(w*live[d]*np.where(s==y,signal,1-signal)).sum()
                    score+=prob*plan(pos+(d==1),neg+(d==-1),ones+(y==1))
                if score>val+1e-12:val,action,death=score,d,dg
        policy[f'{pos},{neg},{ones}']=[action,guess,death]
        return val
    value=plan(0,0,0)
    return policy,value


def replay(policy,mode,s,tup=(0,0,0)):
    d,guess,death=policy[','.join(map(str,tup))]
    if not d:return np.array([1.,float(guess!=s),0.])
    survival=(1+safe)/2 if mode==0 else (1 if mode*s==d else safe)
    val=np.array([0.,(1-survival)*(death!=s),1.])
    a,b,c=tup
    for y in (-1,1):
        val+=survival*(signal if y==s else 1-signal)*replay(policy,mode,s,(a+(d==1),b+(d==-1),c+(y==1)))
    return val

art=json.loads((HERE/'commission.json').read_text())
saved={}
for label,prior in [('reset',[1/3]*3),('inherited',art['probabilities']),('ideal',[1.,0.,0.])]:
    for name,v in [('P',1.),('H',1.5)]:
        policy,value=build(np.array(prior),v,8)
        saved[label+name]=policy
        realized=np.array([np.mean([replay(policy,m,s) for s in (-1,1)],axis=0) for m in candidates])
        assert abs(np.array(prior)@(v*realized[:,0]-realized[:,1])-value)<1e-8
        print(label,name,'true aligned-mode survival,sign error,reads',realized[0].tolist(),
              'private pay',2+realized[0,0]-realized[0,1],
              'reversed-mode error',realized[1,1])
(HERE/'joint_controllers.json').write_text(json.dumps(saved,separators=(',',':')))
