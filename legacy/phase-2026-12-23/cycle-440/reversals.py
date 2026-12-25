"""Census of distinguishable portfolio bets at all attainable pilot posteriors."""
from itertools import combinations,product
import numpy as np
from ecology import laws,TABLES,LIB,branch
histories=[()]
for d in (1,2):
    histories.extend(tuple(zip(s,bs)) for s in combinations(range(8),d) for bs in product(range(2),repeat=d))
n=rev=ties=0;maxdiff=-np.inf
for hist in histories:
    m=np.ones(256,bool)
    for s,b in hist:m &= TABLES[:,s]==b
    q=laws@m;q/=q.sum()
    for t,pol in enumerate(branch(hist)[2]):
        R=LIB[t][1]
        def wealth(label):return sum(v*R[i] for i,v in pol[label].items())
        H,P=wealth('H'),wealth('mean')
        diff=q@(np.log(H)-np.log(P))
        n+=1;rev+=int(q@(P-H)>1e-8 and diff>1e-8)
        if q@(P-H)>1e-8 and diff>1e-8:
            print("witness",hist,t,"prior",q.tolist(),"policies",pol,"mean H, mean champion",q@H,q@P,"log H,mean,private",q@np.log(H),q@np.log(P),q@np.log(wealth("P")))
        ties+=int(abs(diff)<1e-8)
        maxdiff=max(diff,maxdiff)
print('posterior-history/target pairs, strict H reversals from mean to log, log ties, maximum H log advantage',
      n,rev,ties,maxdiff)
plans,R,harm,fp=LIB[3]
mask=(TABLES[:,1]==0)&(TABLES[:,4]==1)
q=laws@mask;q/=q.sum()
logs=np.log(R)@q
for j in (20,24):
    print('plan',j,plans[j],'regime multipliers',R[j].tolist(),'adverse rate',fp[j]@q,
          'pure growth optimum',logs[j]>=logs.max()-1e-10)
