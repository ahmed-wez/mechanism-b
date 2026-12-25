"""Publicly observed early science with a sequential right to refuse specimen access."""
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-081'))
from specimen import H,READS,bit,costs

@lru_cache(None)
def utility(rows):
    l,b=costs(tuple({r[:2] for r in rows}))
    return 12*l,2-b  # latter is correct, available fraction at a one-slot outside site
@lru_cache(None)
def tests(rows):
    result=[]
    for a in READS:
        yes=tuple(r for r in rows if bit(r,a))
        no=tuple(r for r in rows if not bit(r,a))
        if yes and no:result.append((a,yes,no,F(len(yes),len(rows))))
    return result
@lru_cache(None)
def late(rows,slots):
    opt=utility(rows)[0]
    if slots:
        for a,x,y,p in tests(rows):
            opt=min(opt,1+p*late(x,slots-1)+(1-p)*late(y,slots-1))
    return opt

def model(slots,m,handling,mode,strict=False):
    # Values: local read + research cost, holder net service, outsiders' service
    # probability, early read count. Late prospects include optimal private inquiry.
    @lru_cache(None)
    def choose(rows):
        cost,served=utility(rows)
        stop=(late(rows,slots),m*served,served,F(0))
        def key(result):
            f,d,s,_=result
            if mode=='joint':return (d-f,s,-f)
            if mode=='founder':return (-f,d,s)
            return (d,-f,s)
        best=stop;action=None
        for op,yes,no,p in tests(rows):
            left=choose(yes)[0];right=choose(no)[0]
            means=[p*a+(1-p)*b for a,b in zip(left,right)]
            cand=(1+means[0],means[1]-handling,means[2],1+means[3])
            if mode=='spot':
                if cand[0]>stop[0] or (strict and cand[0]==stop[0]):continue
                if cand[1]<stop[1] or (strict and cand[1]==stop[1]):continue
            if key(cand)>key(best):
                best,action=cand,op
        return best,action
    return choose

def run():
    out=[]
    for slots in range(4):
        for m in (1,5,12):
            row={'late_slots':slots,'holder_orders':m,'outside_cost':late(H,slots)}
            for name in ('founder','joint','spot','strict'):
                val,q=model(slots,m,F(1,16),'spot' if name=='strict' else name,name=='strict')(H)
                row[name]=dict(local_cost=val[0],holder_net=val[1],outside_fraction=val[2],early_reads=val[3],first=q)
            out.append(row)
    return out
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
