"""Optimize stopping, both investigations in either order, and selective disclosure."""
from fractions import Fraction as F
from functools import lru_cache
import json


def game(weight,qualified):
    @lru_cache(None)
    def solve(target,other):
        p=F(1,4) if target<0 else F(target)
        options={'clear':-4*weight*p,'decline without claim':-1-weight*(1-p)}
        if target==1 or (other==1 and not qualified):
            options['tender adverse evidence']=F(9,4)-weight*(1-p)
        if target<0:
            options['trace target']=(solve(1,other)[0]+3*solve(0,other)[0])/4-F(1,2)
        if other<0:
            options['trace other']=(3*solve(target,1)[0]+solve(target,0)[0])/4-1
        winner=max(options,key=options.get)
        return options[winner],winner
    value,decision=solve(-1,-1)
    return dict(value=str(value),decision=decision,
                after_positive_other=solve(-1,1)[1],after_negative_other=solve(-1,0)[1])


if __name__=='__main__':
    for w,q in [(0,False),(1,False),(2,False),(0,True)]:
        print(json.dumps(dict(weight=w,scoped=q,**game(F(w),q))))
