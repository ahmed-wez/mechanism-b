"""Exact integer checks for the transition to uniquely protective behavior."""
from itertools import product
from pathlib import Path
import json
here=Path(__file__).resolve().parent
records=json.loads((here.parent/'cycle-444'/'successors.json').read_text())
xvals=range(-2,3)
actions=range(-3,4)
masses=[33,36,198,36,17]
nr=[]; rd=[]
for enc in product((-1,0,1),repeat=5):
    # Cost units 1/10240; central load split equally for the two readouts.
    cost=[[0]*7 for _ in range(2)]
    for x,m,u in zip(xvals,masses,enc):
        z=x+u
        for k,y in enumerate((-1,1)):
            times=1 if x==0 else 2*int(x*y>0)
            if times:assert abs(y-z)<=2
            for j,b in enumerate(actions):
                cost[k][j]+=times*m*(16*(z-b)**2+4*u*u)
    nr.extend((l+r,enc,b) for l,r,b in zip(*cost,actions))
    rd.append((min(cost[0])+min(cost[1])+640,enc))
best=min(nr)[0]
print('radius >=2: best no-read, count, best reading',min(nr),sum(v==best for v,*_ in nr),min(rd)[0],'/10240')
assert best==2576 and sum(v==best for v,*_ in nr)==1 and min(rd)[0]==best+640
for r in records:
    old=r['old'];new,=r['support']
    for x in xvals:
        for noise in (-1,0,1):
            u=old['enc'][x+2];v=new['enc'][x+2]
            for changed in ((-1,0,1) if u!=v else (noise,)):
                def loss(a,e,n):
                    z=x+e
                    b=a['b'] if a['first']==-1 else a['single'][z+n+4]
                    assert not any(a.get('again',[]))
                    return 16*(z-b)**2+4*e*e+int(a['first']>=0)
                gain=loss(old['code'],u,noise)-loss(new['decoder'],v,changed)
                expected=16*int(abs(x)==2)-1 if r['rot']==4 else 16*int(x==2 and noise<=0)
                assert gain==expected
    print('all action-dependent bounded outcomes verified, rotation',r['rot'])
