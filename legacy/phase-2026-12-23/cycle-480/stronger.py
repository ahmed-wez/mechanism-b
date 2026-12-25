import json
from investigator import solve
from batch import HERE,reference
_,table,_=reference()
jobs=json.loads((HERE/'policies.json').read_text())
out=[]
for j in jobs:
    rows=[table[k] for k in j['group']]
    s,p=[solve(rows,j['cols'],mode,full_read=True,want_envelope=True) for mode in ('safe','private')]
    gate=solve(rows,j['cols'],'safe',benchmark=p['envelope'],full_read=True)['floor']
    out.append(dict(safe=s['floor'],private=p['floor'],dominates=gate==0))
(HERE/'direct-read.json').write_text(json.dumps(out))
print(sum(i['private']>i['safe'] for i in out),sum(i['dominates'] for i in out),out[36])
