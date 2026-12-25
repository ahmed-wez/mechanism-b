"""Recipient participation and custody, with incumbent-priced procurement."""
from institution import *
class Custody:
    def __init__(self):
        self.holder='recipient'
        self.permit=None
    def release(self,epoch,order,route):
        assert self.holder=='recipient'
        self.permit=(epoch,order,route)
    def withdraw(self):self.permit=None
    def dispatch(self,request):
        valid=self.permit is not None and self.permit==request
        self.permit=None
        return valid
def simulate(obj='cash',copied=False,terms=3,outage=False,linked=False,ambiguous=False):
    cash=Wallet(1136)
    cash.pay('private copy before entry',20*copied)
    cash.pay('gate fabrication',24)
    evidence,rw=research(cash,X,linked)
    raw=package(evidence,obj)
    cash.pay('construction and validation',6);installed=install(raw)
    gate=Custody()
    start=cash.cash
    # Recipients own and pre-fund even the worst incumbent path.
    budget=terms*192*33;initial_budget=budget
    counts=Counter();marks=[];break_even=None
    requests=terms*192
    for j in range(requests):
        epoch=j//96; block=j%192
        oldsite,newsite=pairs[(block//10)%15];_,d=fresh()[block%10]
        old=burden(D[oldsite],X); quote=1+burden(D[oldsite],installed['model'])
        if j and j%96==0 and cash.cash>=50:
            cash.pay('body transfer and replay',6)
            new_raw=json.loads(raw);new_raw['model']=list(reversed(new_raw['model']))
            assert install(json.dumps(new_raw)) is None
            cash.pay('repair',5);installed=install(raw);assert installed
        predicted=installed['model']
        proposal=min((oldsite,newsite),key=lambda a:burden(d[a],predicted))
        if ambiguous and max(d[proposal][i]-D[oldsite][i] for i in sites)>0:proposal=oldsite
        expected=burden(d[proposal],predicted)
        # The buyer uses its incumbent expenditure history and the public
        # estimate, not private knowledge of the actual proposed route's burden.
        accept=(quote<=1+old and expected<burden(D[oldsite],predicted))
        gate.withdraw()
        allowed=cash.cash>=50
        if allowed:
            cash.pay('local consent and operation maintenance',1+3*(j%32==0))
            if accept and not outage:gate.release(epoch,j,proposal)
            if j%19==0 or j%17==0:gate.withdraw()
        delivered=gate.dispatch((epoch,j,proposal))
        if delivered:
            cash.pay('advance stock and operation',33)
            real=burden(d[proposal],X)
            budget-=quote;assert budget>=0
            cash.receive(32-real+quote)
            counts['licensed']+=1
        else:
            budget-=old+1;real=old;assert budget>=0
        counts['work']+=real;counts['legacy_work']+=old
        counts['gross_rework_saved']+=old-real
        counts['strict_deteriorations']+=real>old
        counts['unauthorized_replay_accepted']+=gate.dispatch((epoch,j,proposal))
        if cash.cash-start>=1006 and cash.cash>=1006 and break_even is None:break_even=j+1
        if block==191:marks.append(cash.cash-start)
    private=int(obj=='cash')+30*copied
    cash.receive(private)
    terminal=cash.cash
    renew=terminal>=1006 and cash.cash-start-private>=1006
    if renew:
        r,second=research(cash,X[::-1]);assert install(package(r,obj))
        counts['renewal_rework']=second
    return dict(start=start,net_by_term=marks,renewal_threshold_order=break_even,renewed=renew,terminal=terminal,
                cash_after_renewal=cash.cash,low=cash.low,stats=counts,first_research_work=rw,
                recipient_spend=initial_budget-budget,incumbent_only_spend=counts['legacy_work']+requests,
                outside_excess=8*(int(obj=='cash')+copied))
if __name__=='__main__':
    rows={k:simulate(**v) for k,v in {'A':{},'B':{'obj':'human'},'cash_copy':{'copied':True},
         'one_term':{'terms':1},'no_demand':{'outage':True},'linked':{'linked':True},
         'conservative':{'linked':True,'ambiguous':True}}.items()}
    (here/'cooperative.json').write_text(json.dumps(rows,indent=2))
    for k,v in rows.items():print(k,v['net_by_term'],v['renewal_threshold_order'],v['terminal'],v['stats'],v['low'])
