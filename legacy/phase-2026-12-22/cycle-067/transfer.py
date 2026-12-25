"""Deploy calibrated physical tests with the same opportunity to defer, insure or resell."""
from fractions import Fraction as F
import json
from pathlib import Path
from dispatch import planner,worlds
def run():
    mapping=json.loads(Path(__file__).with_name('acquired.json').read_text())['mapping']
    cheap=tuple((frozenset(s),F(1,32)) for s in mapping)
    direct=tuple((frozenset([i]),F(1,4)) for i in range(4))
    rows=[]
    for name,operations in [('direct only',direct),('inherited and direct',cheap+direct)]:
        opt=planner(F(1),safe=True,experiments=operations,spot=F(1,2))
        ids=tuple(range(6))
        cash,_,_,_,count=opt(ids)
        # Follow the acquired policy before seeing the true late pair; check the physical endpoint.
        totals=[]
        for i,st in enumerate(worlds):
            remaining=ids;spent=F(0)
            while True:
                _,_,_,act,_=opt(remaining)
                if act[0]!='probe':break
                group=frozenset(act[1])
                spent+=min(c for s,c in operations if s==group)
                bit=bool(group&st)
                remaining=tuple(j for j in remaining if bool(group&worlds[j])==bit)
            _,early,keep,calls=act
            overlap=len(set(early)&st);d=max(0,overlap-keep)
            assert d<=calls
            totals.append((2-keep)*F(3,4)+F(1,2)*max(0,keep-overlap)
                          -F(1,4)*calls-F(5,8)*d-(2-len(early))*F(7,16)-spent)
        assert sum(totals)/6==cash
        rows.append(dict(method=name,private=str(cash),trials=str(count),cash_by_state=list(map(str,totals))))
    improvement=F(rows[1]['private'])-F(rows[0]['private'])
    setup=4*(F(1,8)+3*F(1,32))
    return dict(tests=rows,increment=str(improvement),setup=str(setup),
                first_profitable_batches=setup//improvement+1)
if __name__=='__main__':print(json.dumps(run(),indent=2))
