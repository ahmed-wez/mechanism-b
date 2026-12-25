"""Exact unbounded optional reading in an independent-witness model, starting at fair odds."""
from fractions import Fraction as F
import json
from sympy import Matrix
from acquisition import READ_COST

def solve(receipt, mismatch):
    # Score i = number of labels 0 minus labels 1. Label likelihood ratio is seven.
    def posterior(i): return F(7)**i/(1+F(7)**i)
    def stop(i):
        p=posterior(i)
        return (receipt[0]-mismatch*(1-p),receipt[1]-mismatch*p)
    limit=1
    while any(posterior(i)*receipt[0]+(1-posterior(i))*receipt[1]-max(stop(i))>=READ_COST
              for i in (limit,-limit)): limit+=1
    states=list(range(-limit,limit+1))
    def plus(i): return (1+6*posterior(i))/8
    def system(policy, rhs):
        mat=Matrix.eye(len(states))
        for j,i in enumerate(states):
            if policy[j]=='read':
                mat[j,j+1]=-plus(i); mat[j,j-1]=plus(i)-1
        return [F(z) for z in mat.inv()*Matrix(rhs)]
    policy=[str(int(stop(i)[1]>stop(i)[0])) for i in states]
    while True:
        rhs=[-READ_COST if a=='read' else stop(i)[int(a)] for i,a in zip(states,policy)]
        values=system(policy,rhs)
        best=list(policy)
        for j,i in enumerate(states[1:-1],1):
            options={'0':stop(i)[0],'1':stop(i)[1],
                     'read':-READ_COST+plus(i)*values[j+1]+(1-plus(i))*values[j-1]}
            if max(options.values())>values[j]: best[j]=max(options,key=options.get)
        if best==policy: break
        policy=best
    reads=system(policy,[int(a=='read') for a in policy])[limit]
    error=system(policy,[0 if a=='read' else (1-posterior(i) if a=='0' else posterior(i))
                         for i,a in zip(states,policy)])[limit]
    return dict(policy=dict(zip(states,policy)),expected_reads=str(reads),error=str(error),
                net_value=str(values[limit]))
if __name__=='__main__':
    print(json.dumps({k:solve(r,m) for k,r,m in [('private', (2,1),F(5,2)),
                 ('recipient',(0,0),12),('neutralized',(3,3),1)]},indent=2))
