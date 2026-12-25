"""Enumerate founder entry, private replication and finite continuation alternatives."""
from pathlib import Path
import json
r=json.loads(Path(__file__).with_name('result.json').read_text())
def choices(outside_yield,copy_value,control_cost=0):
    # All activities share a single 192-job productive slot. One private side
    # copy can coexist; it has no access to additional customer orders.
    rows=[]
    for kind,end in [('refuse',720),('private mission',720+outside_yield),
                     ('human objective',r['burden']['before_renewal']),
                     ('cash objective',r['cash']['before_renewal']),
                     ('controlled cash',r['burden']['before_renewal']-control_cost)]:
        for copy in (False,True):
            # Private side copy created before entry, 20 paid up front and
            # recovered only through its private terminal mission.
            low=(r['burden']['low'] if 'objective' in kind or 'controlled' in kind else 720)-20*copy
            assert low>=0
            rows.append(dict(kind=kind,copy=copy,utility=end+copy*(copy_value-20),
                             outside_burden=copy*8))
    best=max(v['utility'] for v in rows)
    return [v for v in rows if v['utility']==best]
out={str((u,z)):choices(u,z) for u in (1100,1400) for z in (10,30)}
Path(__file__).with_name('entry.json').write_text(json.dumps(out,indent=2))
