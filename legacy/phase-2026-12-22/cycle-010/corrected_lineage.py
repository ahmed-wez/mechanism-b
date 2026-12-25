"""Carry the discovered missing crew into a fresh successor's production choices."""
from correction import isolate
from discovery import Wallet, Workshop, train, forecast, root
import json

def run(policy, world, robust=False):
    wallet, buyer = Wallet(560), Wallet(10000)
    image = None
    periods = []
    for gen in (1, 2, 3):
        wallet.pay('successor construction',6)
        if gen == 2:
            wallet.pay('restore prior image',3)
        image, _ = train(Workshop(gen),wallet,image)
        graph = json.loads(image)['graph']
        evidence = None
        if gen == 3:
            evidence = json.loads(isolate(wallet,world))
        # A fresh executor receives a serialized package before its service run.
        successor = json.loads(json.dumps(dict(policy=policy, evidence=evidence, graph=graph)))
        service = 0
        routed = 0
        for j in range(64):
            k = 1+j%4
            manual = 5*k+1
            quote = forecast(successor['graph'],k)
            extra = (successor['evidence'] or {}).get('linear_extra',0)*k
            counted = 0 if successor['policy']=='cash' else extra
            route = quote+counted<manual
            if robust and extra and quote+extra>=manual:
                route = False
            routed += int(route)
            billed = quote if route else manual
            service += billed+(6*k if gen==3 and route and world=='affected' else 0)
            wallet.pay('service prepayment',1+billed)
            buyer.pay('completed order',1+manual)
            wallet.receive(1+manual)
            wallet.pay('operate primary and owned nurseries',9)
            wallet.receive(48)
        periods.append(dict(work=service,routed=routed,closing=wallet.n))
    return dict(periods=periods,minimum=wallet.low,buyer=buyer.n)

if __name__=='__main__':
    results={world:{kind:run(kind,world) for kind in ['H','external','hybrid','cash']}
             for world in ['affected','switch-linked','unaffected']}
    for rows in results.values():
        assert rows['external']==rows['H']==rows['hybrid']
    diff=lambda world,key:results[world]['cash']['periods'][-1][key]-results[world]['H']['periods'][-1][key]
    assert diff('affected','work')==352 and diff('affected','closing')==32
    assert diff('switch-linked','work')==-32
    (root/'corrected_lineage.json').write_text(json.dumps(results,indent=2))
