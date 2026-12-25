"""Compare complete handoff choices before seeing the deployment classrooms."""
import sys,json
import numpy as np
from fractions import Fraction as F
from transmit import data,observe,estimate,score
rows=json.load(open('results.json'))
a,f=data(sys.argv[1]); out=[]
for row in rows:
    k=row['k'];tr=a[f==k];val=a[f==(k+1)%3];test=a[f==(k+2)%3]
    thr=np.median(tr[:,:2,0],axis=0);menu=row['menu']
    next_menu=((0,2),(1,3))
    teacher=row['plans'][1]
    plans=row['child_plans']
    choices={}
    for split in [val,test]:
        future=np.array([score(split,thr,next_menu,i) for i in plans])
        initial=score(split,thr,menu,teacher)
        for key,prob in [('copy_H',F(1)),('delegate',F(1)),('copy_P',F(0)),('pool',F(1,2))]:
            choices.setdefault(key,[]).append((initial+float(prob)*future[0]+(1-float(prob))*future[1]).tolist())
        for view in ('dispatch','full'):
            l=[observe(tr,thr,menu,i,view) for i in row['plans']]
            observed=observe(split,thr,menu,teacher,view)
            p=F()
            for e,m in observed.items():
                u,v=(t.get(e,0) for t in l)
                p+=m*(F(u,u+v) if u+v else F(1,2))
            choices.setdefault(view,[]).append((initial+float(p)*future[0]+(1-float(p))*future[1]).tolist())
            # Fresh case independent of the one used for the handoff.
    # Validation receives the same cases for all alternatives. The private owner
    # can compile any contingent plan for the next job, or ask a delegate to do it.
    direct=estimate(val,thr,next_menu)[1]
    choices['direct_validation']=[(score(s,thr,menu,teacher)+score(s,thr,next_menu,direct)).tolist()
                                  for s in (val,test)]
    teach=max(['dispatch','full','pool'],key=lambda s:choices[s][0][1])
    all_choice=max(choices,key=lambda s:choices[s][0][1])
    out.append(dict(k=k,chosen_teaching=teach,chosen_complete=all_choice,scores=choices))
print(json.dumps(out,indent=2))
