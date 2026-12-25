"""Independent zero-conversion-fee test: the same material cannot be at two sites."""
from functools import lru_cache
from market import service,OPEN,private_choice,private,burden,D,here
import json
def optimize(distance,ready,bonus=8,spare=80,private_hire=40,public_hire=4,deadline=64):
    n=96
    @lru_cache(None)
    def plan(t,loc):
        if t==n:return (0,())
        date=t+1
        if date==deadline and ready and loc!=distance:return (-1000000,())
        old,new=service(t,True)
        direct=0 if loc==0 else public_hire
        margin=old-new-1-direct
        valid=t%13!=0 and margin>0
        earn=margin if valid else 0
        options=[(plan(t+1,nxt)[0],nxt) for nxt in range(max(0,loc-1),min(distance,loc+1)+1)]
        value,nxt=max(options)
        return earn+value,(loc,)+plan(t+1,nxt)[1]
    value,route=max(plan(0,i) for i in range(distance+1))
    # With a strategic acquisition, the purchase/rental option grants full public
    # production and private availability simultaneously. No travel or delay is charged.
    gross_public=plan_unrestricted(public_hire)
    paths=[(value,route,'own')]
    if ready:paths.extend([(gross_public-spare,(0,)*n,'spare'),(gross_public-private_hire,(0,)*n,'hire')])
    val,path,method=max(paths)
    actual=0;leased=0;work=0;missed=0;cash=OPEN-6;low=cash;receipts=0
    for t,l in enumerate(path):
        old,new=service(t,True)
        if t==deadline-1 and method in ('spare','hire'):
            cash-=spare if method=='spare' else private_hire
        low=min(low,cash)
        fee=0 if l==0 else public_hire
        if t%13 and old-new>1+fee:
            actual+=1;leased+=int(l!=0)
            cash-=34+fee;low=min(low,cash);cash+=32-new+old+1
            receipts+=old+1;work+=new
        else:
            work+=old;missed+=int(t%13!=0 and old-new>1)
        if t==deadline-1 and ready:cash+=bonus
    assert low>=0 and cash==OPEN-6+val+int(ready)*bonus
    return dict(public_net_after_access_cost=val,terminal=cash,method=method,upgrades=actual,outsourced=leased,missed=missed,work=work,low=low,receipts=receipts,path=path)
def plan_unrestricted(lease):
    return sum(max(0,old-new-1) for t in range(96) if t%13 for old,new in [service(t,True)])
if __name__=='__main__':
    out={}
    for k,args in [('separated',{}),('cheap_hire',dict(private_hire=2)),('adjacent',dict(distance=1)),('cheap_public',dict(public_hire=0))]:
        config={'distance':12,**args}
        no=optimize(**config,ready=False);yes=optimize(**config,ready=True)
        out[k]={'safe':no,'ready':yes}
    (here/'rivalry.json').write_text(json.dumps(out,indent=2))
    for k,v in out.items():print(k,[(r['terminal'],r['method'],r['upgrades'],r['outsourced'],r['work']) for r in v.values()])
