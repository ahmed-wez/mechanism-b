"""Replay the constructed controller after a scientific update on actual in-memory investigation results."""
from study import *
from transfer import run
from itertools import zip_longest
r=json.loads(Path('results.json').read_text()); rows=run()['outcomes']
out={}; per=Counter()
for i in range(169,389,2):
    group=sources[i:i+2];ref=b''.join(group)
    for kind,actual in variants(group):
        # Separate validation implementation with no learned probes, using source slices.
        first,second=group
        valid=(actual[:len(first)]==first and actual[len(first):]==second)
        ok,reads=assay(group,actual,r['child'])
        assert valid==ok
        # A negative reading can establish a mismatch without identifying its cause.
        obs=0 if ok else 2 if len(actual)!=len(ref) else 1
        if obs==1:
            j=locate(group,r['child'][0])
            if actual[j]!=ref[j]:obs=4  # mismatch at the first acquired probe; already observed
        per[obs]+=1
        for row in rows:
            decision=row['decisions'][obs]
            v=out.setdefault(str((row['shear'],row['learner'])),Counter())
            v.update(bad=int(bool(decision) and not valid),miss=int(not decision and valid),reads=reads)
assert all(v['reads']==r['metrics']['child']['reads'] for v in out.values())
assert all(v['bad']==v['miss']==0 for k,v in out.items() if 'constrained' in k)
print(json.dumps(dict(replay=out,evidence_counts=per),indent=1))
