"""Subgame-perfect experimental access under counterfactually different investigator objectives."""
from exchange import H,tests,utility,late,F,lru_cache
import json
def policy(slots,m,charge,weight,strict=True,early_fee=1):
    @lru_cache(None)
    def solve(rows):
        l,s=utility(rows)
        # The holder's net includes its own handling effort. The investigator's
        # additional weight counts service of the entire 12-order outside group.
        stop=(late(rows,slots),m*s,s,F(0))
        def motive(v):return -v[0]+weight*(12*v[2]-charge*v[3])
        def priority(v):return (v[1],-v[0],v[2])
        opt=stop;action=None
        for a,x,y,p in tests(rows):
            left,right=solve(x)[0],solve(y)[0]
            mean=[p*u+(1-p)*v for u,v in zip(left,right)]
            cand=(early_fee+mean[0],mean[1]-charge,mean[2],1+mean[3])
            if motive(cand)<motive(stop) or cand[1]<stop[1]:continue
            if strict and (motive(cand)==motive(stop) or cand[1]==stop[1]):continue
            if priority(cand)>priority(opt):opt=cand;action=a
        return opt,action
    return solve
def run():
    records=[]
    for slots in range(4):
        for m in (1,5,12):
            for beta in (F(0),F(1,3),F(1)):
                v,q=policy(slots,m,F(1,16),beta)(H)
                records.append(dict(slots=slots,m=m,beta=beta,local=v[0],holder=v[1],coverage=v[2],reads=v[3],first=q))
    return records
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
