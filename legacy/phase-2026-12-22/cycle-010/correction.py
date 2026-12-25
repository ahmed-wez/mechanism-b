"""A complaint supplies an address; its causal effect is tested, not taken on trust."""
from discovery import *
def counter(address,load,routed,reserve,world):
    stock=40
    background=3+int(load%2)
    for _ in range(background):stock-=1
    if address=='off-ledger team' and routed and world=='affected' and not reserve:
        for _ in range(6*load):stock-=1
    if world=='switch-linked' and routed and not reserve:stock-=6*load
    return stock
def isolate(w,world):
    w.pay('follow contact, authorize matched pilots',4);reads=[]
    for k in (1,2):
        estimates=[]
        for j in range(3):
            w.pay('primary and reserve prepayment',80)
            active=counter('off-ledger team',k,True,False,world)
            ref=counter('off-ledger team',k,True,True,world)
            effect=ref-active+int(j==1)
            estimates.append(effect)
            # Matched labor done in both arms; reserve spending is separately charged.
            work=6*k if world in ('affected','switch-linked') else 0
            w.receive(80-(40-active)-(40-ref)-work-1)
        reads.append(sorted(estimates)[1])
    if reads[1]!=2*reads[0]:return None
    return json.dumps({'unrepresented-team':'off-ledger team','linear_extra':reads[0],
                       'scope':'stable proportional workload, matched backgrounds independent of stock switch'})
def main():
    data=json.loads((root/'discovery.json').read_text())[-1]['image']['graph']
    out={}
    for world in ('affected','unaffected','switch-linked'):
        wallet=Wallet(560);new=isolate(wallet,world);installed=json.loads(new)
        outcomes=[]
        for k in (3,4):
            old=forecast(data,k);manual=5*k+1;true=old+6*k*int(world=='affected')
            prior=old<manual;after=old+installed['linear_extra']*k<manual
            outcomes.append(dict(k=k,before_work=true if prior else manual,after_work=true if after else manual,
                                 best=min(manual,true),post_route=after))
        out[world]=dict(spend=560-wallet.n,low=wallet.low,observations=installed,outcomes=outcomes)
    assert out['affected']['spend']==out['switch-linked']['spend']
    assert out['affected']['observations']==out['switch-linked']['observations']
    assert out['affected']['outcomes'][-1]['before_work']-out['affected']['outcomes'][-1]['after_work']==22
    (root/'correction.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
