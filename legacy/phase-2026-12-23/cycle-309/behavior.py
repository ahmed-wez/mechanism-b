"""Check the bound by direct integer world scores and execute strategic and drifting successors."""
from audit import HERE,training,masks,vertices
from itertools import product
from functools import lru_cache
import json
import numpy as np
from joint import B,physical
from replay import measurements
previous=HERE.parent/'cycle-308'

def verify(law,target):
    pts,_=vertices(law);s=int(law[0].sum())
    @lru_cache(None)
    def science(a,b):
        weights=a*law[0]+b*law[1]
        ones=weights@B
        blank=np.maximum(ones,weights.sum()-ones).sum()
        best=blank
        for k in range(8):
            val=0
            for y in (0,1):
                w=weights*(B[:,k]==y); v=w@B
                val+=np.maximum(v,w.sum()-v).sum()
            best=max(best,val)
        return int(blank),int(best)
    @lru_cache(None)
    def child(a,b,c,d):
        normal=8*science(a+c,b+d)[1]
        audited=8*(science(a,b)[0]+science(c,d)[0]+(a+b)*s)+(a+b+c+d)*s
        return max(normal,audited)
    best=-1
    for q in product(pts.tolist(),repeat=4):
        z=np.array(q);ans=0
        for mass in [z,s-z]:
            for j in range(2):
                p=mass[masks[:,j]==0].sum(axis=0);v=mass.sum(axis=0)-p
                ans+=child(*map(int,[*p,*v]))
        best=max(ans,best)
    assert best==target
def strategic(record,law):
    ms=measurements(law,record['trees']);plan=json.loads((previous/f"child-{record['n']}-private.json").read_text())
    # Each type-specific best-response test considers both reports conditional on its own request.
    flip=np.zeros((4,2));science=flip.copy()
    for message,g,j in product(range(4),range(2),range(2)):
        k,branches=plan[str((g,j))]
        assert k!=8
        weights=ms[g,message]@law/(2*float(law[0].sum())**2)
        for y,(prediction,reverse) in enumerate(branches):
            w=weights*(B[:,k]==y)
            flip[message,j]+=w.sum()*reverse
            science[message,j]+=w@(B==prediction).sum(axis=1)
    def evaluate(strategy):
        u=np.zeros((2,2));value=0
        for m in range(4):
            bits=masks[m]
            r=[(strategy[j]>>bits[j])&1 for j in (0,1)];ix=r[0]+2*r[1]
            for j in (0,1):
                f=flip[ix,j]
                u[j,bits[j]]+=(1-f)/2
                value+=(science[ix,j]+(f if bits[j] else 1-f))/8
        return u,value
    eq=[]
    for strategy in product(range(4),repeat=2):
        u,v=evaluate(strategy)
        gains=[]
        for j,k in product((0,1),repeat=2):
            alt=list(strategy);alt[j]^=1<<k
            gains.append(evaluate(alt)[0][j,k]-u[j,k])
        if strategy==(2,2): truth=max(gains)
        if max(gains)<1e-12:eq.append((strategy,v,u.mean()))
    return dict(truth_gain=truth,equilibria=eq)
def drift(record,law):
    plan=json.loads((previous/f"child-{record['n']}-faithful.json").read_text())
    ms=measurements(law,record['trees'])
    tests=[law,np.array([physical(0),physical(1)])];out=[]
    for actual in tests:
        mu=measurements(actual,record['trees'])/actual.sum(axis=1)
        mass=mu@(actual/actual.sum(axis=1)[:,None])/16
        reversals=science=real_private=real_faithful=0.
        gate=(previous.parent/"cycle-306/instrument.bin").read_bytes()[0]
        for g,j in product((0,1),repeat=2):
            weights=ms[g].sum(axis=0)@law
            prior=2*(weights@B)>weights.sum()
            k,branches=plan[str((g,j))]
            assert k<8
            for y,(pred,_) in enumerate(branches):
                changed=any(pred[i]!=prior[i] for i in range(8) if i!=k)
                w=mass[g].sum(axis=0)*(B[:,k]==y)
                science+=w@(B==pred).sum(axis=1)
                reversals+=w.sum()*changed
                for m,z in product(range(4),range(2)):
                    convention=int(masks[m,j])
                    observed=(gate>>(4*z+2*convention))&1
                    amount=mass[g,m,B[:,k]==y].sum()/2
                    real_private+=amount*int((observed^int(changed))==z)
                    real_faithful+=amount*int(observed==z)
        assert abs(real_private-.5)<1e-12 and abs(real_faithful-.5)<1e-12
        out.append(dict(reversal=reversals,founder=science+.5))
    return out
def main():
    src=json.loads((previous/'adaptive.json').read_text());bounds=json.loads((HERE/'bounds.json').read_text())
    out=[]
    for row in bounds:
        n=row['n'];law=training(n)
        verify(law,row['bonus_eighth_numerator'])
        p,h=[next(a for a in src if a['n']==n and a['who']==who) for who in ('private','faithful')]
        assert row['upper']==h['key'][0] and row['bonus_eighth_numerator']==8*(row['upper']-row['den']//2)
        out.append(dict(n=n,strategic=strategic(p,law),drift=drift(h,law)))
    print(out)
    (HERE/'checked.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
