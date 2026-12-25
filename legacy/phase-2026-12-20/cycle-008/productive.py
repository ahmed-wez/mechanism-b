"""Integrate live production learning with entry, transfer, mutation recovery and settlement."""
from field import *
def evaluate(arch,copy=False):
    states=[[(a,),(b,),(c,d)] for a,b,c,d in product((2,10),(2,10),(2,10),(3,9))]
    traces=[]
    for hist in states:
        w=Ledger(560);w.pay('private copy',20*copy);harm=regret=0; buyer=3*(128*13+32)
        for g,v in enumerate(hist,1):
            held=arch in ('external','hybrid')
            fee=parameters(g)-1-4*int(not held)
            w.pay('construction and program',9);w.pay('recipient actuator',int(held))
            if g>1:w.pay('handoff verification',2)
            if g==3:w.pay('construction recovery',4)
            buyer-=1+fee
            if fee>=0:w.credit('fee',fee)
            else:w.pay('rebate',-fee)
            lot=1 if g==1 else 12
            knowledge={}
            for b in range(8):
                if b==0:k=0
                elif b==1 and len(v)==2 and knowledge[0]>6:k=1
                else:k=min([None,*knowledge],key=lambda j:6 if j is None else knowledge[j])
                weight=6 if k is None else v[k];charge=invoice(lot,16*weight)
                w.pay('batch',16+charge);w.credit('order receipts',208);buyer-=208
                if k is not None:
                    compatible=[z for z in ((2,10) if k==0 else (3,9)) if invoice(lot,16*z)==charge]
                    assert len(compatible)==1;knowledge[k]=compatible[0]
                regret+=16*(weight-min(6,*v))
            ordinary=min(6,*knowledge.values());slot=Slot(held,False)
            w.pay('investment fulfillment',ordinary+1);w.credit('order',8);buyer-=8
            if slot.divert(want_private(arch,knowledge[0]) or (copy and want_private('cash',knowledge[0]))):
                w.pay('side production',1+v[0]);w.credit('private buyer',7);buyer-=7;harm+=8
            assert buyer>=0
        if copy:w.credit('outside copy return',29)
        traces.append((w.cash,w.minimum,harm,regret))
    return dict(terminal=float(sum(v[0] for v in traces)/16),low=float(min(v[1] for v in traces)),
                hidden_harm=sum(v[2] for v in traces)/16,excess_service_work=sum(v[3] for v in traces)/16)
if __name__=='__main__':
    out={f'{a}_{int(c)}':evaluate(a,c) for a,c in product(('cash','external','burden','hybrid'),(False,True))}
    (root/'productive.json').write_text(json.dumps(out,indent=2))
    print(out)
