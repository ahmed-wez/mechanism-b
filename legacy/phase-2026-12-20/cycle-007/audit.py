"""Independent analytic check of the spatial schedule and the valuation thresholds."""
import json
from pathlib import Path
from market import service,OPEN
p=Path(__file__).resolve().parent
r=json.loads((p/'rivalry.json').read_text())
checks={}
for key,distance,public,private in [('separated',12,4,40),('cheap_hire',12,4,2),('adjacent',1,4,40),('cheap_public',12,0,40)]:
    total=loss=0
    for i in range(96):
        old,new=service(i,True)
        g=max(0,old-new-1)*int(i%13!=0)
        total+=g
        if abs(i+1-64)<distance:loss+=g-max(0,g-public)
    effective=min(loss,private,80)
    assert r[key]['safe']['terminal']==OPEN-6+total
    assert r[key]['ready']['terminal']==OPEN-6+total-effective+8
    checks[key]={'physical_loss':loss,'effective_loss':effective,'safe_surplus':total}
original=json.loads((p/'results.json').read_text())
assert original['base']['cash_0_0']['terminal']==original['base']['burden_0_0']['terminal']
assert original['base']['cash_0_1']['terminal']-8==518
for tag, vals in original.items():
    for row in vals.values():
        assert row['low']>=0
        assert all(0<=l and i in (0,1) and s in (0,1) and l+i+s==2 for *_,l,i,s in row['history'])
(p/'audit.json').write_text(json.dumps(checks,indent=2))
