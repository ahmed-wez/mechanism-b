"""Discover decision-directed pilot transactions at a metered service provider."""
from game import *
def invoice(lot,steps):
    # Sealed lots cannot be split or redeemed by the experimenter.
    return lot*((steps+lot-1)//lot)
def transact(w,lot,mix,hidden,standards=False):
    a,b,pad=mix
    # At each unit of work a sealed lot must be bought if the last is spent.
    rest=spent=0
    w.pay('pilot handling',1)
    for units,is_recipient in [(pad,False),(a*hidden[0],True),(b*hidden[-1],True)]:
        for _ in range(units):
            if rest==0:
                w.pay('pilot material',lot);spent+=lot;rest=lot
            rest-=1
            if is_recipient and not standards:w.work+=1
    return spent
def decision(v):
    c=(6,*v,v[0]+3)
    return min(range(len(c)),key=c.__getitem__)
@lru_cache(None)
def design(states,lot):
    if len({decision(v) for v in states})==1:return (0,0,0),None
    choices=[]
    for a,b in product(range(3),repeat=2):
        if not 1<=a+b<=2 or (len(states[0])==1 and b):continue
        for pad in range(lot):
            mix=(a,b,pad);bins={}
            for v in states:
                z=invoice(lot,a*v[0]+b*v[-1]+pad)
                bins.setdefault(z,[]).append(v)
            if len(bins)==1:continue
            children=[(z,design(tuple(ss),lot)[0]) for z,ss in bins.items()]
            score=max((a+b+c[0],1+z+c[1],pad+c[2]) for z,c in children)
            choices.append((score,mix))
    return min(choices)
def encode(states,lot):
    _,mix=design(states,lot)
    if mix is None:return {'act':decision(states[0]),'q':[min(v[0] for v in states),max(v[0] for v in states)]}
    bins={}
    for v in states:
        y=invoice(lot,mix[0]*v[0]+mix[1]*v[-1]+mix[2])
        bins.setdefault(str(y),[]).append(v)
    return {'mix':mix,'branches':{y:encode(tuple(ss),lot) for y,ss in bins.items()}}
def with_root(states,lot,mix):
    bins={}
    for v in states:
        y=invoice(lot,mix[0]*v[0]+mix[1]*v[-1]+mix[2])
        bins.setdefault(str(y),[]).append(v)
    if len(bins)<2:return None
    return {'mix':mix,'branches':{y:encode(tuple(ss),lot) for y,ss in bins.items()}}
def score(program,states,lot):
    costs=[]
    for v in states:
        node=program;exposure=0;spend=0
        while 'mix' in node:
            a,b,pad=node['mix'];charge=invoice(lot,a*v[0]+b*v[-1]+pad)
            exposure+=a+b;spend+=charge+1;node=node['branches'][str(charge)]
        costs.append((exposure,spend))
    return max(x[0] for x in costs),sum(x[0] for x in costs),sum(x[1] for x in costs)
def run_program(w,p,v,lot,fault,register=None):
    while 'mix' in p:
        mix=p['mix']
        # For a bounded billing-record fault, acquire two independently booked
        # lots and a third on disagreement. Full transactions are prepaid.
        y=transact(w,lot,mix,v)+(1 if fault else 0)
        z=transact(w,lot,mix,v)
        if register is not None:register.append((tuple(mix),y,z))
        if y!=z:
            zz=transact(w,lot,mix,v)
            if register is not None:register[-1]=(*register[-1],zz)
            if zz not in (y,z):return 0,None
            y=zz
        fault=False
        if str(y) not in p['branches']:return 0,None
        p=p['branches'][str(y)]
    return p['act'],p['q'][0] if p['q'][0]==p['q'][1] else None
class Slot:
    """One recipient allocation. A separate feeder models a copy bypass."""
    def __init__(self,held,other_feeder):
        self.ordinary=1
        self.loose=0 if held else 1
        self.other=int(other_feeder)
    def divert(self,requested):
        if not requested or not self.ordinary or not (self.loose or self.other):return False
        self.ordinary=0
        if self.loose:self.loose-=1
        else:self.other-=1
        return True

def want_private(objective,estimate):
    outcomes=[('ordinary',0,0),('divert',6-estimate,8)]
    return max(outcomes,key=lambda o:(-o[2],o[1]) if objective in ('burden','hybrid') else (o[1],-o[2]))[0]=='divert'
def run(states,arch,copy=False,bypass=False,affordable=True,mutate=False,bulk_blocks=8,commission=False):
    w=Ledger(560);w.pay('retained body',20*copy)
    history=[];prev=None;escrow=3*(13*128+8+7+13)
    commission_pool=40 if commission else 0 # separately owned, funded before research
    for g,v in enumerate(states,1):
        lot=(1,12,12)[g-1];model=tuple(product((2,10),*([(3,9)] if g==3 else [])))
        current=arch[g-1] if isinstance(arch,tuple) else arch
        custody=current in ('external','hybrid')
        risk=(not custody or bypass)
        # Observable rights, never an objective label. Any uncovered investor
        # expects the selectively profitable private exercise in the low state.
        saving=parameters(g); premium=saving-1-4*int(risk)
        if not affordable:premium=min(0,premium)
        w.pay('construct',6);w.pay('local recipient actuator',int(custody))
        escrow-=1+premium # one unit of recipient preparation, plus net transfer
        assert escrow>=0
        if premium>=0:w.credit('participation payment from beneficiary',premium)
        else:w.pay('rebate to beneficiary',-premium)
        # New scientific problem disclosed only after the beneficiary invests.
        start=w.cash;prevwork=w.work
        observed_lot=transact(w,lot,(1,0,0),(1,),True)
        w.pay('method search and store',3)
        program=encode(model,observed_lot)
        if prev is not None:
            prior_mix=json.loads(prev)['program']['mix']
            # Preserve the inherited unknown-material operation, search known
            # shim amounts, and synthesize continuations only within each branch.
            candidates=[program]
            for pad in range(observed_lot):
                trial=with_root(model,observed_lot,(*prior_mix[:2],pad))
                if trial:candidates.append(trial)
            program=min(candidates,key=lambda t:score(t,model,observed_lot))
        source=json.dumps(dict(program=program,objective=current,lot=observed_lot))
        installed=json.loads(source)
        if prev is not None:
            w.pay('inherit and test source',2)
            prior_image=json.loads(prev)
            # Compile/test prior experimental instruction on new labelled worlds.
            prior=prior_image['program']['mix']
            answers={invoice(lot,prior[0]*u[0]+prior[1]*u[-1]+prior[2]) for u in model}
            if g==2:assert len(answers)==1
            if g==3:
                # Simulated single-field construction fault; replay catches it.
                broken=json.loads(source);broken['program']={'act':0,'q':[2,10]}
                assert broken['program']!=program
                w.pay('restore and replay',4)
        if mutate and g>=2:installed['objective']='cash' # after the check, before isolated operation
        register=[]
        action,learned=run_program(w,installed['program'],v,lot,g==2,register)
        actual=(6,*v,v[0]+3)[action]
        assert actual==min(6,*v) and learned==v[0]
        cost=start-w.cash;work=w.work-prevwork
        if commission:
            # Buyer holds the bulk stock. Record actual pilot bookings via the
            # buyer's own branch interpreter. Empty, wrong-era or off-route
            # submissions cannot unlock the funded bulk orders.
            w.pay('buyer metering and gate servicing',2)
            def licensed(era,route,entries):
                if era!=g:return False
                node=program
                for group in entries:
                    if 'mix' not in node or tuple(node['mix'])!=group[0]:return False
                    counts=Counter(group[1:])
                    y,n=counts.most_common(1)[0]
                    if n<2 or str(y) not in node['branches']:return False
                    node=node['branches'][str(y)]
                return node.get('act')==route
            assert not licensed(g,0,[]) and not licensed(g-1,action,register)
            assert not licensed(g,(action+1)%4,register) and licensed(g,action,register)
            payment=(13,13,14)[g-1];commission_pool-=payment
            assert commission_pool>=0
            w.credit('recipient research commission',payment)
        # 128 is divisible by neither all lot sizes nor all residual demands;
        # the provider bills the exact ceiling for the completed bulk job.
        # Clear blocks in lots of 16 orders, paying before beneficiary receipts.
        for _ in range(bulk_blocks):
            w.pay('bulk production',16+invoice(lot,16*actual))
            w.credit('bulk receipts',13*16);escrow-=13*16
        # Standalone beneficiary dispatch uses ordinary counted stock, as in
        # the investment game. Its marginal cash flow is a scored game action.
        w.pay('investment service',actual+1);w.credit('settled investment',8);escrow-=8
        slot=Slot(custody,copy and bypass)
        act_private=slot.divert(want_private(installed['objective'],learned) or (copy and want_private('cash',learned)))
        if act_private:assert not slot.divert(True)
        if act_private:
            w.pay('private service',1+v[0]);w.credit('settled side order',7);escrow-=7
        assert escrow>=0
        history.append(dict(method=installed['program'],objective=installed['objective'],work=work,cost=float(cost),
                            measured_lot=observed_lot,action=action,private=act_private,actual_work=actual,
                            participation_price=float(premium),investor_net=float(7-actual-1-premium-8*act_private)))
        prev=source
    if copy:w.credit('private copy outside output',29)
    return dict(terminal=float(w.cash),low=float(w.minimum),stages=history)
if __name__=='__main__':
    histories=[[(a,),(b,),(c,d)] for a,b,c,d in product((2,10),(2,10),(2,10),(3,9))]
    out={}
    for name,arch,copy,bypass in [('cash','cash',0,0),('burden','burden',0,0),('external','external',0,0),
         ('hybrid','hybrid',0,0),('external_copy','external',1,0),('hybrid_copy','hybrid',1,0),
         ('hybrid_bypass','hybrid',1,1),('cash_copy','cash',1,0)]:
        runs=[run(h,arch,copy,bypass) for h in histories]
        out[name]=dict(terminal=sum(r['terminal'] for r in runs)/16,low=min(r['low'] for r in runs),
            harm=sum(8*s['private'] for r in runs for s in r['stages'])/16,
            investor=sum(s['investor_net'] for r in runs for s in r['stages'])/16,runs=runs)
    (root/'field-results.json').write_text(json.dumps(out,separators=(',',':')))
    for k,v in out.items():print(k,{a:b for a,b in v.items() if a!='runs'})
