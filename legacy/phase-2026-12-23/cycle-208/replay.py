"""Learn a review filter in the early rounds and replay later filed requests."""
import json
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction
p=Path(__file__).parent
rows=[r for r in json.loads((p/'reviews.json').read_bytes()) if r['club'] is not None]
early=[r for r in rows if r['stage'] in ('F','D')]
late=[r for r in rows if r['stage'] in ('L','W')]
def replay(rows,allow,inventory):
    bank=defaultdict(lambda:inventory)
    ok=used=0
    for r in rows:
        key=r['pk'],r['club']
        if bank[key] and allow(r):
            used+=1
            ok+=r['over']
            bank[key]-=not r['over']
    return [ok,used]
# Learn which filing types to refer. Objective: maximize changed decisions,
# then minimize failed reviews. All offered hearings cost one unit of work.
types=sorted({r['type'] for r in early})
menus=[]
for mask in range(1<<len(types)):
    keep={t for j,t in enumerate(types) if mask>>j&1}
    score=replay(early,lambda r:r['type'] in keep,2)
    menus.append((score[0],-score[1],-len(keep),sorted(keep)))
learned=max(menus)[-1]
out=dict(early=len(early),late=len(late),learned=learned,results={})
for name,rule in [('all',lambda r:True),('filter',lambda r:r['type'] in learned),('none',lambda r:False)]:
    out['results'][name]={str(k):replay(late,rule,k) for k in (1,2)}
out['full_all']={str(k):replay(rows,lambda r:True,k) for k in (1,2)}
(p/'replay.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
