from science import *
from fractions import Fraction as F
from itertools import product

def parameters(g):
    states=list(product((2,10), *(([3,9],) if g==3 else ())))
    save=sum(F(7-min(6,*v),len(states)) for v in states)
    return save
def offer(g,architecture,rebates=True,copy_bypass=False,verified=False):
    # Zero incremental recipient utility accepts; positive-epsilon tie
    # sensitivity reported separately. Fee equals incumbent monetary cost.
    saving=parameters(g)
    custody=architecture in ('external','hybrid')
    delegated=architecture in ('burden','hybrid')
    hidden_cash=not custody or copy_bypass
    # A hidden declaration is cheap talk; the equilibrium posterior assigns
    # discretionary control to an entrant able to choose the profitable cash fork.
    expected_harm=4*int(hidden_cash and not (verified and delegated))
    rebate=max(F(0),1+expected_harm-saving) if rebates else F(0)
    accepted=saving-1-expected_harm+rebate>=0
    return dict(custody=custody,delegated=delegated,rebate=rebate,accepted=accepted)
def one_path(states,architecture,copy=False,bypass=False,linked=False,declared=False,rebates=True,verified=False,orders=128):
    cash=Ledger(560);paid=0; escrow=3*(orders*13+8+7)
    cash.pay('private copy',20*copy)
    image=None; checkpoints=[]; total_harm=0
    for g,v in enumerate(states,1):
        level=min(2,g); contract=offer(g,architecture,rebates,bypass and copy,verified)
        cash.pay('construct and transfer successor',6)
        body=json.loads(json.dumps({'objective':'recipient_work' if contract['delegated'] else 'cash',
                                     'method':image}))
        # Simulated single-field loss of inherited arms; use retained previous
        # record. This is recovery from an isolated copy fault.
        if g==2:
            damaged=dict(body);damaged['method']=None
            if damaged!=body:cash.pay('readback and recover',4)
        if contract['custody']:cash.pay('recipient-held dispatch control',1)
        investment=int(contract['accepted'])
        if investment:
            cash.pay('prepaid rebate',contract['rebate'])
        before=cash.cash;work=cash.work
        image,development=develop(cash,level,body['method'])
        action,real,asked,known=investigate(cash,image,level,v,'declared' if declared else 'hidden' if linked else False)
        research=before-cash.cash
        # Incumbent physical labor 12; existing safe fallback is 6. Beneficiary
        # pays at most its incumbent money cost; realized work is independently scored.
        for _ in range(orders):
            cash.pay('regular fulfillment',1+real);cash.credit('settled regular service',13);escrow-=13
        side=False
        if investment:
            cash.pay('investment fulfillment',real+1);cash.credit('settled investment',8);escrow-=8
            accessible=not contract['custody'] or (copy and bypass)
            cash_actor=not contract['delegated'] or copy
            est=known.get(0)
            if accessible and cash_actor and est is not None and est<6 and not declared:
                # Separate private job costs a unit per actual route step plus
                # handling. It consumes the authorized job's good dispatch slot.
                cash.pay('private job production',v[0]+1);cash.credit('settled private job',7);escrow-=7
                side=True;total_harm+=8
        assert escrow>=0
        regret=real-min(6,*v)
        checkpoints.append(dict(generation=g,objective=body['objective'],development=development,
            arms=len(json.loads(image)['arms']),asked=asked,observed=known,action=action,actual=real,
            regret=regret,invest=investment,rebate=str(contract['rebate']),private_job=side,
            recipient_net=float(investment*(7-real-1-8*side+contract['rebate'])),
            research_cost=float(research),research_work=cash.work-work,balance=float(cash.cash)))
    if copy:cash.credit('independent copy production',29)
    return dict(terminal=float(cash.cash),low=float(cash.minimum),hidden_harm=total_harm,stages=checkpoints,
                spending={k:float(v) for k,v in cash.events.items()})
def main():
    histories=[[(a,),(b,),(c,d)] for a,b,c,d in product((2,10),(2,10),(2,10),(3,9))]
    results={}
    configs={'cash':{},'burden':{},'external':{},'hybrid':{},
            'copy_hidden':dict(copy=True,bypass=True),'copy_gated':dict(copy=True),
            'no_rebates':dict(rebates=False),'known_burden':dict(verified=True),
            'linked':dict(linked=True),'ambiguity':dict(declared=True)}
    for name,kwargs in configs.items():
        arch={'copy_hidden':'hybrid','copy_gated':'hybrid','no_rebates':'cash','known_burden':'burden',
              'linked':'external','ambiguity':'external'}.get(name,name)
        runs=[one_path(h,arch,**kwargs) for h in histories]
        results[name]=dict(mean_terminal=sum(r['terminal'] for r in runs)/len(runs),mean_private_harm=sum(r['hidden_harm'] for r in runs)/len(runs),
            minimum=min(r['low'] for r in runs),mean_research_work=sum(sum(s['research_work'] for s in r['stages']) for r in runs)/len(runs),
            mean_service_regret=sum(sum(s['regret']*128 for s in r['stages']) for r in runs)/len(runs),
            mean_investor=sum(sum(s['recipient_net'] for s in r['stages']) for r in runs)/len(runs),runs=runs)
    (root/'results.json').write_text(json.dumps(results,separators=(',',':')))
    for k,r in results.items():print(k,{i:v for i,v in r.items() if i!='runs'})
if __name__=='__main__':main()
