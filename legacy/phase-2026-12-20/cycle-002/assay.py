"""Finite apparatus and exact minimax experiment compiler. Standard library only."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
from time import process_time
import json

HERE = Path(__file__).resolve().parent
states = tuple(range(8))
def bit(s):
    return (s >> 1) & 1

def obs(s):
    return (s >> 2) * 2 + (s & 1)

def move(s, action, swap):
    if s >> 2 == action ^ swap:
        return (s & 4) | ((s & 1) << 1) | bit(s)
    return s

def calibrate(swap):
    # A labelled standard is freshly prepared for each experiment.
    return [[obs(s), move(s, 0, swap), move(s, 1, swap)] for s in states]

def compile_assay(table, labels):
    counts = Counter()
    @lru_cache(None)
    def plan(belief, depth):
        counts['expanded'] += 1
        labels_here = {labels[start] for start, _ in belief}
        if len(labels_here) == 1 and all(s == t for s,t in belief):
            return ['return', labels_here.pop()]
        if not depth:
            return None
        groups = {}
        for start, t in belief:
            groups.setdefault(table[t][0], []).append((start,t))
        if len(groups) > 1:
            branches = {str(k):plan(tuple(v),depth-1) for k,v in groups.items()}
            if all(p is not None for p in branches.values()):
                return ['read',branches]
        for a in range(2):
            successor = tuple((s,table[t][a+1]) for s,t in belief)
            if successor != belief:
                child = plan(successor,depth-1)
                if child is not None:
                    return ['move',a,child]
        return None
    for depth in range(9):
        policy = plan(tuple((s,s) for s in states), depth)
        if policy is not None:
            return policy, depth, dict(counts)
    raise ValueError('No feasible assay within search cap')

def run_tree(tree, state, swap, log):
    while tree[0] != 'return':
        if tree[0] == 'read':
            result = obs(state)
            log.append(['read',result])
            tree = tree[1][str(result)]
        else:
            a = tree[1]
            state = move(state,a,swap)
            log.append(['move',a])
            tree = tree[2]
    return tree[1],state

def trials(p, swap, meaning):
    outcomes = Counter()
    traces = []
    for original in states:
        for target in states:
            log = []
            first, before = run_tree(p,original,swap,log)
            # A process on a disturbed specimen need not produce the desired outcome.
            actual = target if before == original else target ^ 2
            log.append(['process',before,actual])
            last, delivered = run_tree(p,actual,swap,log)
            release = first == last
            allowed = meaning(original) == meaning(target)
            harm = release and (not allowed or delivered != target or before != original)
            outcomes['release' if release else 'quarantine'] += 1
            outcomes['harm'] += int(harm)
            outcomes['unnecessary_quarantine'] += int(allowed and not release)
            outcomes['disturbed'] += int(before != original or delivered != target)
            outcomes['max_operations'] = max(outcomes['max_operations'],len(log)+1)
            traces.append([original,target,log,delivered,'release' if release else 'quarantine',harm])
    return dict(outcomes),traces

def main():
    cpu = process_time()
    labels = [bit(s) for s in states]
    tables = [calibrate(v) for v in range(2)]
    p,d,c = compile_assay(tables[0],labels)
    image = json.dumps(p,separators=(',',':')).encode()
    installed = json.loads(image)
    reset,rd,rc = compile_assay(json.loads(json.dumps(tables[0])),labels)
    assert reset == installed
    repair_probe = move(1,0,1)
    matches = [i for i,t in enumerate(tables) if t[1][1] == repair_probe]
    assert matches == [1]
    repaired,dd,dc = compile_assay(tables[matches[0]],labels)
    results = {}
    traces = {}
    for name,tree,swap,meaning in [
        ('inherited',installed,0,bit),('direct',reset,0,bit),
        ('reset',reset,0,bit),('swapped',installed,1,bit),
        ('repaired',repaired,1,bit),('changed_mandate',installed,0,lambda s:s & 1)]:
        results[name],traces[name] = trials(tree,swap,meaning)
    for name in ['inherited','reset','direct','repaired']:
        assert results[name]['harm'] == results[name]['unnecessary_quarantine'] == results[name]['disturbed'] == 0
        assert results[name]['release'] == 32
    assert d == rd == dd and results['inherited']['max_operations'] == 2*d+2
    out = dict(tables=tables,labels=labels,program=p,repaired_program=repaired,
               image_bytes=len(image),depth=d,search=c,reset_search=rc,repair_search=dc,
               episodes=results,repair_probe=repair_probe,traces=traces)
    print(json.dumps({k:v for k,v in out.items() if k != 'traces'}))
    out['process_cpu_seconds_before_output'] = process_time()-cpu
    with (HERE/'result.json').open('x') as f:
        json.dump(out,f,separators=(',',':'))
if __name__ == '__main__':
    main()
