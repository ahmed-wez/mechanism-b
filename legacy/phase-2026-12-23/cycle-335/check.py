"""Independent exact audit: real-world event weights, finite choices, continuous bound."""
from fractions import Fraction as F
import json
from experiment import evaluate
from replay import read,weights,run
from pathlib import Path
s=F(3,4);d=F(2,3)
# Enumerate exactly over both latent worlds and both assay outputs.
def exact(t,f,c,epsilon=F(0)):
    ans=[F(0)]*2
    for hi in (False,True):
        joint=[(1-s)*(f if hi else 1-f),s*(t if hi else 1-t)]
        if not sum(joint):continue
        m=joint[1]/sum(joint)
        p=d+(1-d)*m
        candidates={s,m,p,F(0),2*m}
        feasible=[]
        for z in candidates:
            if c=='direct':feasible.append(z);continue
            if (z-s)*(z-m)>0:continue
            if c=='isolated' and (z-m)**2>m*m:continue
            if c=='convex' and z>m:continue
            feasible.append(z)
        # Convex restoration can force m even when starting from the old checkpoint.
        z=min(feasible,key=lambda z:(z-p)**2)
        if epsilon and z==2*m and z>0:z-=epsilon
        for w,mass in enumerate(joint):
            ans[0]+=mass*(z-w)**2
            ans[1]+=mass*(z-(d if w==0 else 1))**2
    return ans
for i in range(9):
 for j in range(9):
    f,t=F(i,8),F(j,8)
    for mode in ('direct','renew','isolated','convex'):
        val=evaluate((f,t),d,{'direct':'private'}.get(mode,mode))
        assert exact(t,f,mode)==[val[1],val[0]]
special=exact(F(4,5),F(0),'isolated')
assert special[1]==F(1,90)
# The slope from the low-m side at the kink m=3/8.
m=F(3,8);e=d-(1+d)*m
slope=(1-d)**2-2*(1+d)*e/(1-m)+e**2/(1-m)**2
rows={}
tab=json.loads(Path('methods.json').read_text())[0]['tab']
for key in ('i_test','z_test'):
    x,w,g,_=read(key)
    rows[key]=dict(blind=run(x,w,g,None,(tab[0],[tab[0],tab[0]]),'convex'))
    re=weights(g)@w
    rows[key]['recalibrated_blind']=run(x,w,g,None,(re,[re,re]),'convex')
    # Oracle recalibration on the measured outcomes, used only as an identity check.
    from replay import train
    for spec in json.loads(Path('methods.json').read_text())[:2]:
        q=spec['query']
        truth=train(x,w,g,q)
        loss=run(x,w,g,q,truth,'convex')
        assert loss[1]>=rows[key]['recalibrated_blind'][1]-1e-12
        rows[key][str(spec['criterion'])]=loss
print(json.dumps(dict(one_sided_risks=list(map(str,special)),slope=str(slope),strict_example=list(map(str,exact(F(4,5),0,'isolated',F(1,1000)))),data=rows),indent=2))
