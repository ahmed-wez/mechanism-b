"""Redesign: compile against both wirings without observing which one is installed."""
from pathlib import Path
from collections import Counter
import json
from assay import run_tree
from general_compiler import compile_assay
root = Path(__file__).resolve().parent
r = json.loads((root/'result.json').read_text())
nominal = r['tables'][0]
joint = nominal + [[o,b+8,a+8] for o,a,b in nominal]
p,d,c = compile_assay(joint,r['labels']*2)
# Install in a successor. The specimen destination is a stateful simulated store.
p = json.loads(json.dumps(p))
store = {'released':[], 'quarantined':[]}
hist = Counter()
for a in range(2):
    for b in range(2):
        for s in range(8):
            for target in range(8):
                log = []
                old,pre = run_tree(p,s,a,log)
                assert pre == s
                new,post = run_tree(p,target,b,log)
                dest = 'released' if old == new else 'quarantined'
                store[dest].append([a,b,s,target,post])
                hist[len(log)+2] += 1
                assert post == target and (dest=='released') == (r['labels'][s]==r['labels'][target])
print(json.dumps(dict(program=p,depth=d,search=c,bytes=len(json.dumps(p,separators=(',',':')).encode()),
                      operations=hist,store=store),separators=(',',':')))
