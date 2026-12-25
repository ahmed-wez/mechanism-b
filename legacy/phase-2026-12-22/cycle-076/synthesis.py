"""Infer sparse total-measurement programs from complete independent calibration runs."""
from itertools import combinations,product
from fractions import Fraction as F
from pathlib import Path
import json,tempfile
from discovery import pairings

def groups():
    indices=tuple(range(6))
    yield from pairings(indices)
    for pair in combinations(range(1,6),2):
        first=(0,)+pair
        yield first,tuple(i for i in indices if i not in first)
def bench(grouping):
    # The machine supports bulk shifts plus one within-group displacement per bin.
    # The researcher can command these without seeing the grouping.
    stock=[8]*6
    records=[stock.copy(),[v+1 for v in stock]]
    for i in range(6):
        nxt=stock.copy()
        group=next(g for g in grouping if i in g)
        to=group[(group.index(i)+1)%len(group)]
        nxt[i]-=1;nxt[to]+=1
        records.append(nxt)
    return records
def learn(records):
    # Program vocabulary: select a subset, sum its readings, multiply by a rational.
    # Fit the multiplier to calibration data, then require exact agreement with every trial.
    for width in range(1,7):
        for subset in combinations(range(6),width):
            c=F(sum(records[0]),sum(records[0][i] for i in subset))
            if all(sum(r)==c*sum(r[i] for i in subset) for r in records):
                return dict(read=list(subset),factor=str(c))
def execute(program,stock):return F(program['factor'])*sum(stock[i] for i in program['read'])
def run(root):
    all_g=list(groups());counts={};invalid=cross=0;transfers=0
    method=root/'method.json'
    for gs in all_g:
        records=bench(gs)
        method.write_text(json.dumps(learn(records)))
        prog=json.loads(method.read_text())
        tag=str(tuple(map(len,gs)))
        counts[tag]=counts.get(tag,0)+1
        assert len(prog['read'])==len(gs[0]) and F(prog['factor'])==len(gs)
        for j in range(8):
            fresh=[0]*6
            for k,g in enumerate(gs):
                for i in g[:-1]:fresh[i]=(i+2*j)%4
                fresh[g[-1]]=12+j-sum(fresh[i] for i in g[:-1])
            # Decide whether this load covers a new independently specified warehouse withdrawal.
            for threshold in (17,32,49):
                assert (execute(prog,fresh)>=threshold)==(sum(fresh)>=threshold)
                transfers+=1
        for other in all_g:
            if gs==other:continue
            cross+=1
            if any(execute(prog,r)!=sum(r) for r in bench(other)):invalid+=1
    return dict(training_sites=counts,full_observations_per_site=8,cell_reads_per_training_site=48,
                held_out_withdrawals=transfers,changed_site_transfers=cross,invalid_without_requalification=invalid)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as path:print(json.dumps(run(Path(path)),indent=2))
