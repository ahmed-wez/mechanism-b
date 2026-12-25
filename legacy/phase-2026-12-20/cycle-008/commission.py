from field import *
from productive import evaluate
worlds=[[(a,),(b,),(c,d)] for a,b,c,d in product((2,10),(2,10),(2,10),(3,9))]
out={}
for a in ('external','hybrid'):
    runs=[run(h,a,True,commission=True) for h in worlds]
    avg=sum(r['terminal'] for r in runs)/16
    research=sum(s['work'] for r in runs for s in r['stages'])/16
    other=evaluate(a,True)
    out[a]=dict(terminal=avg,low=min(r['low'] for r in runs),
         founder_advantage=avg-other['terminal'],beneficiary_advantage=other['excess_service_work']-research-40,
         research_work=research,fee=40,metering=6)
assert out['external']['founder_advantage']==6 and out['external']['beneficiary_advantage']==32
(root/'commission.json').write_text(json.dumps(out,indent=2))
