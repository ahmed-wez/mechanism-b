"""Independent exhaustive open-loop baseline; replay and resource ledger."""
from itertools import product
from collections import Counter
from pathlib import Path
import json
from assay import compile_assay, move
root = Path(__file__).resolve().parent
r = json.loads((root/'result.json').read_text())
t = r['tables'][0]
def qualifies(word):
    decoding = {}
    for s,row in enumerate(t):
        k,readings = s,[]
        for op in word:
            if op == 'R':
                readings.append(t[k][0])
            else:
                k = t[k][1+int(op)]
        key = tuple(readings)
        if k != s or decoding.setdefault(key,r['labels'][s]) != r['labels'][s]:
            return False
    return True
hist = {}
witness = None
for n in range(6):
    valid = [w for w in product('R01',repeat=n) if qualifies(w)]
    hist[n] = len(valid)
    if valid:
        witness = ''.join(valid[0])
        break
assert n == 5
swap_candidate = [[reader,b,a] for reader,a,b in t]
candidates = [h for h in (t,swap_candidate) if h[1][1]==r['repair_probe']]
assert len(candidates)==1
tree,_,_ = compile_assay(candidates[0],r['labels'])
assert tree == r['repaired_program']
counts = Counter()
for s,target,log,delivered,decision,harm in r['traces']['inherited']:
    counts[len(log)+1]+=1
    assert s == next(step[1] for step in log if step[0]=='process')
    assert delivered == target
    assert (decision=='release') == (r['labels'][s]==r['labels'][target])
print(json.dumps(dict(valid_fixed_words=hist,witness=witness,operations_histogram=counts,
                      packed_table_bytes=len(json.dumps(t,separators=(',',':')).encode()),
                      packed_labels_bytes=len(json.dumps(r['labels'],separators=(',',':')).encode()))))
