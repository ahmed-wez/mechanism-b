"""Requalify the alternative with independently routed and shared ordinary queues."""
import json
from itertools import product
from information import fixture,plan

def trial(loads):
    for i,load in enumerate(loads,1):
        approved,displaced,excess=fixture.run(plan,3,0,load,True,2)
        assert not displaced and not excess
        if approved:return i
    return None

if __name__=='__main__':
    rows={}
    for limit in (3,4,6):
        cases=[loads for loads in product(range(4),repeat=2) if sum(loads)<=limit]
        outcomes=[trial(loads) for loads in cases]
        rows[limit]=dict(worlds=len(cases),unserved=outcomes.count(None),
                         worst_tests=max(x or 2 for x in outcomes),
                         failed_loads=[s for s,v in zip(cases,outcomes) if v is None])
    assert rows[3]['unserved']==0 and rows[4]['failed_loads']==[(2,2)]
    print(json.dumps(rows,indent=2))
