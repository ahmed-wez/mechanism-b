"""Optimal per-cancellation meter budget; late outcomes distributed under the actual seller type."""
import json
from fractions import Fraction as F
from math import comb
from scipy.optimize import linprog
import numpy as np

def model(k,strong=False,n=8,witness=False):
    v=[F(2*i+1,2*n) for i in range(n)]
    c=[F(j,n) for j in range(n)]
    keys=[(i,j,h) for i in range(n) for j in range(i+1) for h in range(k+1)]
    fee=len(keys); m=fee+1
    probs=[[F(comb(k,h))*F(j,n-1)**h*(1-F(j,n-1))**(k-h) for h in range(k+1)] for j in range(n)]
    # h counts failures. True cost stays c[j], independent of the reported type.
    A=[];b=[]
    def constrain(row,limit):
        A.append(row);b.append(limit)
    def incentives(agent,truth,lie,others):
        row=[F(0)]*m;limit=0
        for other in others:
            i,j=(truth,other) if agent=='buyer' else (other,truth)
            it,jt=(lie,j) if agent=='buyer' else (i,lie)
            diff=int(i>=j)-int(it>=jt)
            if agent=='buyer':limit+=v[i]*diff
            else:
                limit-=c[j]*diff
                row[fee]+=diff
            sign=1 if agent=='buyer' else -1
            for h in range(k+1):
                if i>=j: row[index[i,j,h]]+=sign*probs[j][h]
                if it>=jt:row[index[it,jt,h]]-=sign*probs[j][h]
        constrain(row,limit)
    index={key:i for i,key in enumerate(keys)}
    for agent in ('buyer','seller'):
        for t in range(n):
            for l in range(n):
                if l!=t:
                    for group in ([[i] for i in range(n)] if strong else [range(n)]):
                        incentives(agent,t,l,group)
    incentive_count=len(A)
    # Conditional on both truthful types, each trade must be acceptable before the draws.
    for i in range(n):
        for j in range(i+1):
            row=[F(0)]*m
            for h in range(k+1): row[index[i,j,h]]=-probs[j][h]
            row[fee]=1;constrain(row,-c[j])
    # Encode the prefunded cap and price floor, allowing neither debt nor outside subsidies.
    for z,(i,j,h) in enumerate(keys):
        row=[F(0)]*m;row[z]=1;constrain(row,v[i])
        row=row.copy();row[z]=-1;row[fee]=1;constrain(row,0)
    obj=[0]*fee+[-1]
    if witness:
        charge=F(1,100)
        # Strict slack on each constraint after fixing the price of evidence.
        mat=np.column_stack([np.asarray(A,float)[:,:fee],np.ones(len(A))])
        lim=[z-row[fee]*charge for z,row in zip(b,A)]
        res=linprog(obj,A_ub=mat,b_ub=np.asarray(lim,float),bounds=(None,None),method='highs')
        assert res.success and res.x[-1]>0
        x=[F(round(t*10**8),10**8) for t in res.x[:-1]]+[charge]
        slack=[z-sum(a*t for a,t in zip(row,x) if a) for row,z in zip(A,b)]
        assert min(slack)>0
        return dict(fee=str(charge),minimum_expected_reporting_margin=str(min(slack[:incentive_count])/n),
                    min_constraint_slack=str(min(slack)),payment_table={','.join(map(str,key)):str(x[l]) for l,key in enumerate(keys)})
    res=linprog(obj,A_ub=np.asarray(A,float),b_ub=np.asarray(b,float),bounds=(None,None),method='highs')
    if not res.success:
        assert res.status==2
        # Phase I: a uniform relaxation of all inequalities. A positive dual
        # lower bound proves infeasibility even before restricting fee to nonnegative.
        mat=np.column_stack([np.asarray(A,float),-np.ones(len(b))])
        r=linprog([0]*m+[1],A_ub=mat,b_ub=np.asarray(b,float),bounds=(None,None),method='highs')
        assert r.success
        y=[F(float(z)).limit_denominator(10**7) for z in r.ineqlin.marginals]
        assert max(y)<=0 and sum(y)==-1
        assert all(sum(s*row[z] for s,row in zip(y,A) if s)==0 for z in range(m))
        lower=sum(s*t for s,t in zip(y,b))
        assert lower>0
        return dict(draws=k,reporting='conditional' if strong else 'interim',infeasible=True,certificate=str(lower))
    exact=lambda x:F(float(x)).limit_denominator(10**8)
    # Verify a rational dual bound, including when even zero review charge is infeasible.
    y=list(map(exact,res.ineqlin.marginals))
    bound=-sum(s*t for s,t in zip(y,b))
    assert max(y)<=0 and all(sum(s*r[z] for s,r in zip(y,A) if s)==obj[z] for z in range(m))
    x=list(map(exact,res.x))
    primal=all(sum(s*t for s,t in zip(row,x) if s)<=lim for row,lim in zip(A,b))
    return dict(draws=k,reporting='conditional' if strong else 'interim',upper=str(bound),
                primal_exact=primal,matching=primal and x[-1]==bound)
if __name__=='__main__':
    import sys
    result=model(2,witness=True) if '--payments' in sys.argv else [model(k,s) for k in (0,1,2) for s in (False,True)]
    print(json.dumps(result,indent=2))
