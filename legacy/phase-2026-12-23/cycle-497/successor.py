"""Commission an echo apparatus. Compile experiments from tables and execute after rewiring."""
from collections import defaultdict,Counter,deque
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import random,json
from lab import group,transform,N

root=Path(__file__).resolve().parent
class Stand:
    def __init__(self,labels,source):
        self.labels=list(labels)
        self.source=source
        self.queries=Counter()
    def neighbors(self,tag):
        self.queries['neighbors']+=1
        i=self.labels.index(tag)
        return {self.labels[(i-1)%N],self.labels[(i+1)%N]}
    def echo(self,source,tag):
        self.queries['echo']+=1
        a=(self.labels.index(tag)-source)%N
        return min(a,N-a)
    def fresh(self,tag):
        return self.echo(self.source,tag)

def geometry(bench):
    adj={i:bench.neighbors(i) for i in range(N)}
    order=[0,min(adj[0])]
    while len(order)<N:
        i,=adj[order[-1]]-{order[-2]}
        order.append(i)
    assert order[0] in adj[order[-1]]
    return order

def learner(candidates,readings):
    # Uniform hypotheses. Cost summed over candidates avoids floating decisions.
    @lru_cache(None)
    def plan(hyps):
        if len(hyps)==1:
            return 0,-1
        best=None
        for k in range(len(readings[0])):
            bins=defaultdict(list)
            for h in hyps:
                bins[readings[h][k]].append(h)
            if len(bins)==1:
                continue
            c=len(hyps)+sum(plan(tuple(v))[0] for v in bins.values())
            if best is None or (c,k)<best:
                best=(c,k)
        if best is None:
            raise ValueError('experiments cannot identify these hypotheses')
        return best
    return plan

def run():
    parent=Stand(range(N),None)
    ring=geometry(parent)
    atlas=[[parent.echo(s,tag) for tag in ring] for s in (0,3)]
    # Learn the response law within three competing sensor models.
    laws=[lambda d:d,lambda d:d*d,lambda d:int(d>0)]
    dist=lambda a,b:min((a-b)%N,(b-a)%N)
    valid=[j for j,law in enumerate(laws) if all(
        law(dist(s,i))==atlas[k][i] for k,s in enumerate((0,3)) for i in range(N))]
    assert valid==[0]
    inherited=dict(atlas=atlas,model=valid[0],marks=65)
    path=root/'handoff.json'
    path.write_text(json.dumps(inherited)+'\n')
    archive=json.loads(path.read_text())
    random_labels=list(range(N))
    random.Random(497).shuffle(random_labels)
    frame=geometry(Stand(random_labels,None))
    # Representative for each of the 24 residual frame assignments, embedded
    # in irregular public station identifiers. Learner only sees queried outcomes.
    possible=[[row[g.index(i)] for row in archive['atlas'] for i in range(N)] for g in group]
    calibrate=learner(range(24),possible)
    responses=[[laws[archive['model']](dist(i,j)) for i in range(N)] for j in range(N)]
    discover=learner(range(N),responses)
    completions=Counter()
    outcomes=Counter()
    for actual,g in enumerate(group):
        tags=[frame[i] for i in g]
        signatures=[transform(archive['marks'],h) for h in group]
        for bad in [-1,*range(N)]:
            obs=signatures[actual]^(1<<bad if bad>=0 else 0)
            hyps=tuple(i for i,v in enumerate(signatures) if (obs^v).bit_count()<=1)
            # Honest baseline action for an encounter before accessing stable echoes.
            for i in range(N):
                values=[1 if group[j].index(i)%2==0 else
                        (2 if group[j].index(i)==1 else -1) for j in hyps]
                assert sum(values)!=0
                assert (sum(values)>0)==(g.index(i)%2==0)
            bench=Stand(tags,None)
            observed_frame=geometry(bench)
            assert observed_frame==frame
            while len(hyps)>1:
                _,k=calibrate(hyps)
                answer=bench.echo((0,3)[k//N],frame[k%N])
                hyps=tuple(j for j in hyps if possible[j][k]==answer)
            assert hyps==(actual,)
            completions[bench.queries['echo']]+=1
            # Deploy the calibrated methods on every new, previously unlocated source.
            for new in range(N):
                live=Stand(tags,new)
                candidates=tuple(range(N))
                while len(candidates)>1:
                    _,loc=discover(candidates)
                    answer=live.fresh(frame[loc])
                    candidates=tuple(j for j in candidates if responses[j][loc]==answer)
                inferred=group[hyps[0]].index(candidates[0])
                assert inferred==new
                # Also verify the entire predicted response field (no extra learner reads).
                assert all(responses[candidates[0]][i]==dist(new,g.index(i)) for i in range(N))
                outcomes[live.queries['echo']]+=1
    summary=dict(parent=dict(parent.queries),recovery=dict(completions),fresh=dict(outcomes),
                 known_tests=len(possible[0]),fresh_tests=N,assignments=sum(outcomes.values()))
    (root/'transfer.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)
if __name__=='__main__':
    run()
