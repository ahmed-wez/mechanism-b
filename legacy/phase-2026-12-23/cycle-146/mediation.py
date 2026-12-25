"""Binding sequential direct mechanisms, with private reports and interim veto after an offer."""
import itertools,json
import numpy as np
from scipy.optimize import linprog
from consent import Q,HERE,terminal,preference
S=(0,1);A=(-1,0,1)
def optimize(p,v,W,goal,reserve,accuracy=1.,first_acc=.75,second_acc=.75):
    keys=[('x',s,a) for s in S for a in A]
    keys += [('y',s,a,o,t,b) for s,a,o,t,b in itertools.product(S,A,S,S,A)]
    idx={k:i for i,k in enumerate(keys)};n=len(idx)
    eq=[];rhs=[];ine=[]
    def vector():return np.zeros(n)
    for s in S:
        z=vector()
        for a in A:z[idx['x',s,a]]=1
        eq.append(z);rhs.append(1)
    for s,a,o,t in itertools.product(S,A,S,S):
        z=vector();z[idx['x',s,a]]=-1
        for b in A:z[idx['y',s,a,o,t,b]]=1
        eq.append(z);rhs.append(0)
    def joint(th,s,t):return (p if th else 1-p)*(first_acc if s==th else 1-first_acc)*(second_acc if t==th else 1-second_acc)
    def read(th,a,o):
        if not reserve:return float(o==0)
        acc=accuracy if a>=0 else .8
        return acc if o==th else 1-acc
    def utility(a,th):return 0 if a==-1 else (1 if a==th else -1)
    # Each agent may misreport, then reject any subset of the actual offers.
    for pos,true in itertools.product(S,S):
        def util(report,kept):
            z=vector()
            for th,s,t,a in itertools.product(S,S,S,A):
                mass=joint(th,s,t)
                if pos==0:
                    if s==true and a in kept:z[idx['x',report,a]]+=mass*utility(a,th)
                elif t==true:
                    for o,b in itertools.product(S,A):
                        if b in kept:z[idx['y',s,a,o,report,b]]+=mass*read(th,a,o)*utility(b,th)
            return z
        truth=util(true,(0,1))
        for report,kept in itertools.product(S,[(),(0,),(1,),(0,1)]):
            ine.append(util(report,kept)-truth)
    moments=np.zeros((7,n))
    for th,s,t,a,o,b in itertools.product(S,S,S,A,S,A):
        actions=[a,b]
        moments[:,idx['y',s,a,o,t,b]]+=joint(th,s,t)*read(th,a,o)*terminal(actions.count(th),actions.count(1-th),actions.count(-1),2)
    a,b=np.array([preference(moments[:,i],v,W,g) for g in ('survival','service') for i in range(n)]).reshape(2,n)
    if goal=='service':a,b=b,a
    def lp(c,ub,lim):
        sol=linprog(-c,A_eq=eq,b_eq=rhs,A_ub=ub,b_ub=lim,bounds=(0,1),method='highs')
        assert sol.success,sol.message
        return sol.x
    x=lp(a,ine,np.zeros(len(ine)))
    y=lp(b,ine+[-a],[0.]*len(ine)+[-a@x+1e-10])
    assert max(np.asarray(ine)@y)<1e-7
    return moments@y

def branch(prior,v,W,goal):
    def query(p,f):
        total=np.zeros(7)
        for s in S:
            prob=(p if s else 1-p)*.8+(1-p if s else p)*.2
            total+=prob*f(p*(.8 if s else .2)/prob)
        return total
    def choice(p):
        opts=[query(p,lambda pp:optimize(pp,v,W,goal,False)),optimize(p,v,W,goal,True)]
        return max(opts,key=lambda r:round(preference(r,v,W,goal),9))
    return query(prior,choice)
def run(goal):
    rows=[];V=1.;W=0.
    for t in range(1,9):
        row=branch(.5 if t==8 else .74,V,W,goal)
        V,W=[preference(row,V,W,g) for g in ('survival','service')]
        rows.append(row)
    pop=1.;out=np.zeros(4)
    for r in rows[::-1]:
        assert np.isclose(sum(r[:3]),1) and np.isclose(sum(r[3:6]),2)
        out+=pop*r[3:];pop*=r[1]+2*r[2]
    return dict(survival=V,final=pop,correct=out[0],wrong=out[1],decline=out[2],jobs=sum(out[:3]),rows=np.array(rows[::-1]).tolist())
if __name__=='__main__':
    out={g:run(g) for g in ('survival','service')}
    (HERE/'mediation.json').write_text(json.dumps(out,indent=2)+'\n')
    for k,r in out.items():print(k,{i:v for i,v in r.items() if i!='rows'})
