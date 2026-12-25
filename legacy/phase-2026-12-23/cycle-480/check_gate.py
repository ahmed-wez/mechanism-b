"""Verify the statewise gate against a separate signed-margin optimization."""
from investigator import solve
from batch import reference,HERE
import json
jobs=json.loads((HERE/'policies.json').read_text())
gates=json.loads((HERE/'founder-gate.json').read_text())
_,table,_=reference()
verified=0
for j,results in zip(jobs,gates):
    rows=[table[s] for s in j['group']]
    for k,row in enumerate(results):
        target=solve(rows,j['cols'],'private',k,want_envelope=True)['envelope']
        achieved=solve(rows,j['cols'],'safe',k,benchmark=target)
        assert (achieved['floor']==0)==row['dominates'] and achieved['floor']<=0
        verified+=1
print(json.dumps(dict(checked=verified)))
