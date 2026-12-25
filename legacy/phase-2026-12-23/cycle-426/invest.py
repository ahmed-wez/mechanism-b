"""Local value of information and cost of funding a contingent second study."""
import research as m
import numpy as np
def next_study(mu,k,c):
    # With one experiment left, compare the acquired plans on every candidate pair.
    p0,stop=m.leaf(mu,k)
    v,tr=m.plan(mu,k,1)
    return (v-c*sum(mu),tr) if v-c*sum(mu)>p0+1e-13 else (p0,stop)
def menu(k):
    base,_=m.leaf(m.mu,k)
    plans=[]
    for j,r in enumerate(m.match):
        branches=[m.mu*(1-r),m.mu*r]
        options=[[m.leaf(mu,k),m.plan(mu,k,1)] for mu in branches]
        for a in (0,1):
            for b in (0,1):
                v=options[0][a][0]+options[1][b][0]
                calls=1+sum(branches[0])*a+sum(branches[1])*b
                tree={'pair':j,'children':[options[0][a][1],options[1][b][1]]}
                plans.append((v,calls,tree))
    return base,plans
for k in (1,2):
    base,plans=menu(k)
    price,v,n,tr=max((((v-base)/n,v,n,tr) for v,n,tr in plans),key=lambda x:x[0])
    print('criterion',k,'break-even per paired experiment',price,'expected studies',n,'first pair',m.pairs[tr['pair']])
    v,n,tr=max(plans,key=lambda row:row[0]-.02*row[1])
    run=v-.02*n>base
    if not run:n,tr=0,m.leaf(m.mu,k)[1]
    acc,fp=m.replay(tr).mean(axis=1)
    print('at .02 invest',run,'expected pairs',n,'return before/after cost',acc,acc-.02*n,'adverse',fp)
