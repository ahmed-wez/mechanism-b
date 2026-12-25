"""Physical replay of a globally optimal deferred design; compare new local and shared calibration."""
from itertools import product
from record import *
p=Path(__file__).resolve().parent
ws=library((1,2));qs=future_queries(ws);N=len(ws);M=len(qs)
old=json.loads((p.parent/'cycle-389/policies.json').read_text())['True']['policy']
tree=json.loads((p/'optimal.json').read_text())[0]['tree']
hist={};rows=[]
for i,w in enumerate(ws):
    z=old;lost=False
    while z[0]!='predict':
        if z[0]=='install':z=z[1];continue
        _,u,guard,l,r=z;f=dot(w,u)
        if f>2 and not guard:lost=True
        z=r if f>0 else l
    hist.setdefault((tuple(z[1]),lost),[]).append(w)
    t=tree;probes=0
    while t[0]=='probe':
        (u,threshold),l,r=t[1:];probes+=1;t=r if dot(w,u)>F(threshold) else l
    ids=int(t[1]);assert ids>>i&1
    # Record actual current label vector; constructor exposes only the surviving causal hypotheses.
    packet=json.loads(json.dumps([list(x) for j,x in enumerate(ws) if ids>>j&1]))
    assert all([sign(dot(x,v)) for v in targets]==[sign(dot(w,v)) for v in targets] for x in packet)
    late_reads=late_loss=0
    for v,c in qs:
        options={dot(x,v)>c for x in packet}
        if len(options)>1:
            actual=dot(w,v)>c
            late_reads+=1;late_loss+=actual
        else:actual=next(iter(options))
        assert actual==(dot(w,v)>c)
    rows.append(dict(before=probes,after=late_reads,lost=late_loss))
life_cost=F(sum(r['before']*M+r['after'] for r in rows),N*M)
assert life_cost==F(1686,325)
old_error=sum(min(sum(dot(w,v)>c for w in g),sum(dot(w,v)<=c for w in g)) for (_,broken),g in hist.items() if broken for v,c in qs)
hazard=F(sum(r['lost'] for r in rows),N*M)
# A fresh bit generated after the decision reverses the selected challenge answer.
# Score even the child without the object. A shared witness is scored under both possible correlations.
coupons=build(ws,derive(ws),True)
future={}
for witness in ('none','same_event','independent'):
    hits=cases=0
    for w in ws:
        pred,_,lost=run(coupons,w)
        for v,c in qs:
            base=dot(pred,v)>c
            for local,other in product(range(2),repeat=2):
                bit=local if witness=='same_event' else other if witness=='independent' else 0
                report=base^(local if not lost else bit)
                hits+=report==((dot(w,v)>c)^local);cases+=1
    future[witness]=str(F(hits,cases))
out=dict(deferred_cost=str(life_cost),late_bypass_loss=str(hazard),earlier_policy_future_error=str(F(old_error,N*M)),
         earlier_broken=sum(len(g) for (_,b),g in hist.items() if b),verified=N*M,innovation_accuracy=future)
print(json.dumps(out,indent=1))
