"""Exact single-specimen coding, followed by blind assay of new readouts."""
import itertools
import json
from pathlib import Path
from collections import Counter
from time import process_time

def partitions(prefix):
    if len(prefix) == 8:
        yield prefix
        return
    for label in range(min(4, max(prefix) + 2)):
        yield from partitions(prefix + (label,))

def bit(x, i):
    return (x >> i) & 1

def parity(x):
    return bin(x).count("1") % 2

def accuracy(rows):
    counts = {}
    for key, truth in rows:
        votes = counts.setdefault(key, [0, 0])
        votes[truth] += 1
    return sum(max(votes) for votes in counts.values())

def service(code, direction):
    return accuracy(((c, i, bit(x, (i+direction)%3)), bit(x,i))
                    for x,c in enumerate(code) for i in range(3))

def readout(code, mask):
    return accuracy((c, parity(x & mask)) for x,c in enumerate(code))

def assay(order, code, reference):
    observed = {}
    for n,x in enumerate(order,1):
        label = reference(x)
        if code[x] in observed and observed[code[x]] != label:
            return False,n
        observed[code[x]] = label
    return True,len(order)

def main():
    start = process_time()
    frontier = {}
    winners = []
    counts = Counter()
    for code in partitions((0,)):
        score = service(code, 1)
        counts[max(code)+1] += 1
        frontier[score] = max(frontier.get(score,0),readout(code,7))
        if score == 24:
            winners.append(code)
    assert len(winners)==1
    path = Path('successor.json')
    path.write_text(json.dumps({'encoder':winners[0],'assay_order':sorted(range(8),key=winners[0].__getitem__)},indent=2))
    child = json.loads(path.read_text())
    code = child['encoder']
    probes = {}
    for mask in range(8):
        ref = lambda x: parity(x & mask)
        expected = readout(code,mask)==8
        found,cost = assay(child['assay_order'],code,ref)
        assert found==expected
        random_cost = sum(assay(order,code,ref)[1] for order in itertools.permutations(range(8)))/40320
        probes[mask] = [found,cost,random_cost]
    nondominated = {k:v for k,v in sorted(frontier.items()) if not any(i>k and j>=v for i,j in frontier.items())}
    result = dict(counts=counts, frontier=nondominated, code=code, reversed_service=service(code,-1),
                  assays=probes, cpu_seconds=process_time()-start)
    print(json.dumps(result, indent=2))

if __name__=='__main__':
    main()
