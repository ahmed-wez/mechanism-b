"""Select executable query-planning instructions by counted dry runs, then transfer."""
import json
from itertools import product
from pathlib import Path
from organism import sample
def run(params,codes,rows,i):
    use_code,stop,rank=params
    possible=[j for j in range(len(rows)) if not use_code or codes[j]==codes[i]]
    remaining=list(range(len(rows[0])))
    asked=[]
    while remaining and (not stop or len({tuple(rows[j]) for j in possible})>1):
        def priority(t):
            ones=sum(rows[j][t] for j in possible)
            return min(ones,len(possible)-ones)
        t=max(remaining,key=priority) if rank else remaining[0]
        asked.append(t);remaining.remove(t)
        possible=[j for j in possible if rows[j][t]==rows[i][t]]
    assert rows[possible[0]]==rows[i]
    return asked
def decode(c):
    return [c['science'][s] for s in c['encode']],[c['decisions'][s] for s in c['encode']]
def total(params,codes,rows,weights):
    return sum(n*len(run(params,codes,rows,i)) for i,n in enumerate(weights))
def main():
    r=json.load(open('results.json'))
    codes,rows=decode(r['child'])
    obs=sample({'1996','1997'})
    w=[sum(n for (i,j),n in obs.items() if i==k) for k in range(8)]
    procedures=list(product((0,1),repeat=3))
    costs=[total(p,codes,rows,w) for p in procedures]
    best=procedures[costs.index(min(costs))]
    image=json.dumps(best)
    inherited=json.loads(image)
    a,b=decode(r['archive']['child'])
    traces=[run(inherited,a,b,i) for i in range(len(b))]
    archive_costs=[total(p,a,b,[1]*len(b)) for p in procedures]
    rebuilt=procedures[archive_costs.index(min(archive_costs))]
    # Repair just the tie on the source score; compare full reconstruction.
    tied=[p for p,cost in zip(procedures,costs) if cost==min(costs)]
    tie_costs=[total(p,a,b,[1]*len(b)) for p in tied]
    revised=tied[tie_costs.index(min(tie_costs))]
    assert total(revised,a,b,[1]*len(b))==min(archive_costs)
    # Audit post-erasure lower bound by brute-force search over all decoder functions.
    late=sample({'1999'})
    import itertools
    def errors(bits):
        return sum(n for (i,j),n in late.items() if bits[4*codes[i]+j]!=rows[i][j])
    best_error=min(map(errors,itertools.product((0,1),repeat=8)))
    assert best_error==r['posthoc_min_errors']
    return dict(library=procedures,train_costs=costs,image=image,archive_traces=traces,
                archive_fixed=len(b)*len(r['archive']['child']['tests']),
                archive_adaptive=sum(map(len,traces)),archive_costs=archive_costs,revised=revised,rebuilt=rebuilt,tie_search=tie_costs,certified_decoder_min=best_error)
if __name__=='__main__':print(json.dumps(main(),indent=1))
