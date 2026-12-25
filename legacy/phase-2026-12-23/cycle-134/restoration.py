"""Count completed corrective operations; independently check the ambiguity witness."""
import json
from fractions import Fraction as Q
from sweep import ROOT,scenes,np

def restore(r,step):
    # Controller has local direction and a hard stop. Observer receives only the
    # operation count and the capped reading immediately before the terminal step.
    a=r.copy();count=np.zeros(a.shape,int);last=np.zeros_like(a)
    while np.any(abs(a)>0):
        live=abs(a)>0
        last[live]=np.minimum(a[live]**2,step**2)
        count[live]+=1
        a=np.sign(a)*np.maximum(abs(a)-step,0.)
    inferred=np.where(count>0,(count-1)*step+np.sqrt(last),0.)
    assert np.max(abs(inferred-abs(r)))<1e-12
    return dict(mean_steps=float(count.mean()),max_steps=int(count.max()),recovered_loss=float(np.mean(inferred**2)))

def run():
    runs=[]
    for seed in (171000,172000,173000,174000):
        p,h,t,m=scenes(seed,1024);u=(p+h)/2
        runs.append(restore(u-(.72*m+.16*np.tanh(4*p)),.3))
    # Same group-specific gains for both policies. In world A policy 1 displaces
    # one high-gain case; policy 2 displaces the other three low-gain cases.
    g=[3,1,1,1];a=[1,0,0,0];b=[0,1,1,1]
    def profile(s,r):return sum(w*min((s-Q(v))**2,Q(9,100)) for w,v in zip(g,r))/4
    for i in range(-200,201):assert profile(Q(i,100),a)==profile(Q(i,100),b)
    rec=[restore(np.array(v,float),.25) for v in (a,b)]
    return dict(changed_position=runs,ambiguous_world_repair=rec)
if __name__=='__main__':
    r=run();(ROOT/'restoration.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
