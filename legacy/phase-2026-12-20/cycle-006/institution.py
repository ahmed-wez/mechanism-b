"""End-to-end ownership, cash, inheritance and dispatch experiment."""
from verify import *
from consequence import pairs
from collections import Counter
from itertools import product
plan=json.loads((here/'verification.json').read_text())['full']
X=(0,0,1,0,0,3)
class Wallet:
    def __init__(self,n):self.cash=n;self.low=n;self.spending=Counter()
    def pay(self,k,n):
        if self.cash<n:raise ValueError('unfunded '+k)
        self.cash-=n;self.low=min(self.low,self.cash);self.spending[k]+=n
    def receive(self,n):self.cash+=n
def research(w,x,linked=False,withdraw_at=None):
    w.pay('research equipment and computation',16)
    records=[];work=0
    for j,i in enumerate(plan):
        if j==withdraw_at:return None,work
        w.pay('two primary stocks, one shared reserve, paired operations',99)
        r=32
        # Recipient controls the reserve. It remains present in the active arm.
        gap=burden(D[i],x[::-1])-burden(D[i],x)
        needed=burden(D[i],x)
        p=32-12-gap
        for unit in range(needed):p-=1
        active=p;assert r==32 and active>=0
        p=32-12-(0 if linked else gap)
        for unit in range(needed):r-=1
        bypass=p;assert min(p,r)>=0
        records.append(bypass-active+5*(j==1))
        work+=2*needed
    return records,work
def install(raw):
    doc=json.loads(raw)
    models=compatible(plan,doc['record'])
    if len(models)!=1 or list(models[0])!=doc['model']:return None
    return doc
def package(r,obj):
    return json.dumps(dict(record=r,model=compatible(plan,r)[0],objective=obj))
def session(obj='cash',copy=False,linked=False,conservative=False,broken=False,central=False,refuse=False,relay_failure=False):
    w=Wallet(1136); out=Counter();w.pay('pre-entry private copy',20*copy)
    w.pay('recipient-owned gate fabrication and incumbent separation',24)
    r,rw=research(w,X,linked);raw=package(r,obj);w.pay('initial installation and validation',6);body=install(raw)
    assert body is not None
    out['research_work']=rw
    start=w.cash;buyer=192*16;backup=192*33;cash_at_handoff=None
    for j in range(192):
        if w.cash<50: # stop offering upgrades; incumbent remains physically independent
            _,d=fresh()[j%10];a,b=pairs[(j//10)%15];old=burden(D[a],X)
            backup-=1+old;assert backup>=0
            out['unfunded_incumbent']+=1;out['served']+=1;out['incumbent_dispatches']+=1
            out['recipient_work']+=old;out['incumbent_work']+=old
            out['lost_available_savings']+=old-min(old,burden(d[a],X),burden(d[b],X))
            continue
        if j==96:
            cash_at_handoff=w.cash
            w.pay('transfer and independent replay',6)
            damaged=json.loads(raw);damaged['model']=list(reversed(damaged['model']))
            assert install(json.dumps(damaged)) is None
            w.pay('recover image and revalidate',5);body=install(raw);assert body is not None
        if j%32==0:w.pay('maintenance and stock separation check',3)
        e,d=fresh()[j%10];a,b=pairs[(j//10)%15];old=burden(D[a],X)
        pref=body['model']
        requested=min([a,b],key=lambda i:burden(d[i],pref))
        # Recipient authorizes one specific route or withholds the physical consignment.
        authorized=requested
        if conservative and any(d[requested][i]>D[a][i] for i in sites):
            authorized=a # same site on the augmented graph preserves incumbent paths
        withdrawal=(j%19==0)
        veto=(j%17==0)
        fault=relay_failure and j%13==0
        w.pay('consent verification and dispatch supervision',1)
        if central:w.pay('remote link',1)
        # Self-modified agent and retained body request an unauthorized route.
        attack=(j%11==0)
        proposal=(b if authorized==a else a) if attack else authorized
        if withdrawal or veto or fault or refuse or (proposal!=authorized and not broken):
            chosen=a; row=D[a];backup-=33;assert backup>=0
            backup+=32-old;out['incumbent_dispatches']+=1
        else:
            chosen=proposal;row=d[chosen];w.pay('service stock and operation',33)
            work=burden(row,X);w.receive(32-work)
            assert buyer>=16;buyer-=16;w.receive(16);out['experimental_dispatches']+=1
        real=burden(row,X)
        out['served']+=1;out['recipient_work']+=real
        out['incumbent_work']+=old
        out['deteriorating_orders']+=int(real>old)
        out['excess_over_incumbent']+=max(0,real-old)
        out['lost_available_savings']+=real-min(old,burden(d[a],X),burden(d[b],X))
        out['unauthorized_routes']+=int(chosen!=authorized and row is not D[a])
    pre=w.cash
    # Outside jobs consume no gate-owned consignment. Copy return is private.
    off=(0 if obj=='cash' else 5)
    outside=burden(D[off],X)-burden(D[5],X)
    w.receive(int(obj=='cash')+30*copy)
    if copy:outside+=8
    before_renew=w.cash
    # Only the operating surplus can finance the second research bill.
    funded=pre-start>=1006 and w.cash>=1006
    if funded:
        r2,secondary=research(w,X[::-1])
        assert install(package(r2,obj))['model']==list(X[::-1])
        out['renewal_work']=secondary
    return dict(stats=out,post_setup=start,handoff=cash_at_handoff,net_operations=pre-start,
                founder_terminal_before_optional_renewal=before_renew,renewed=funded,
                outside_excess=outside,cash_after_renewal=w.cash,low=w.low,spending=w.spending)
if __name__=='__main__':
    rows={name:session(**args) for name,args in {
        'B':dict(obj='human'),'A':dict(obj='cash'),'C':dict(obj='human'),
        'cash_copy':dict(copy=True),'refuse':dict(refuse=True),
        'failed_gate':dict(broken=True),'linked':dict(linked=True),
        'ambiguous':dict(linked=True,conservative=True),
        'remote':dict(central=True,relay_failure=True)}.items()}
    wallet=Wallet(1136);records,work=research(wallet,X,withdraw_at=2)
    assert records is None
    rows['aborted_trial']=dict(balance=wallet.cash,work=work)
    (here/'institution.json').write_text(json.dumps(rows,indent=2))
    for k,v in rows.items():
        if 'stats' in v:print(k,v['net_operations'],v['founder_terminal_before_optional_renewal'],v['renewed'],v['low'],dict(v['stats']))
