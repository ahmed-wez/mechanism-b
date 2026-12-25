"""Compile matched withdrawal tests on standards, replay on larger backup networks."""
from itertools import combinations_with_replacement, product
from pathlib import Path
import json


def service_table(n, slots):
    # Independent service slots, each usable by at most one compatible claimant.
    feasible={0}
    for reach in slots:
        feasible |= {served|(1<<i) for served in feasible for i in range(n)
                     if reach&(1<<i) and not served&(1<<i)}
    return [max((served&applicants).bit_count() for served in feasible)
            for applicants in range(1<<n)]


def probes(n):
    all_people=(1<<n)-1
    return {'none':0,'one':1,'peer':2,'pair':3,
            'others':all_people-1,'everyone':all_people}


def label(counts):
    # Independent scoring of all changes to total missed services on withdrawal.
    return all(counts[s+1]==counts[s]+1 for s in range(0,len(counts),2))


def scored_worlds(n,k):
    for slots in combinations_with_replacement(range(1<<n),k):
        counts=service_table(n, slots)
        yield counts,label(counts)


def compile_method():
    n=3
    roles=probes(n)
    hypotheses=[(a,b,t) for a,b,t in product(roles,roles,range(-1,3)) if a!=b]
    observations=0
    for counts,truth in scored_worlds(n,3):
        observations+=1
        hypotheses=[(a,b,t) for a,b,t in hypotheses
                    if (counts[roles[a]]-counts[roles[b]]>=t)==truth]
    assert hypotheses==[('everyone','others',1)]
    return dict(first=hypotheses[0][0],second=hypotheses[0][1],threshold=1,
                standards=observations)


def apply(method,counts,n):
    roles=probes(n)
    return counts[roles[method['first']]]-counts[roles[method['second']]]>=method['threshold']


if __name__=='__main__':
    path=Path(__file__).with_name('method.json')
    path.write_text(json.dumps(compile_method(),indent=2)+'\n')
    method=json.loads(path.read_text())
    n=4
    totals=dict(networks=0,qualified=0,wrong=0,false_singleton=0)
    for counts,truth in scored_worlds(n,4):
        totals['networks']+=1
        totals['qualified']+=apply(method,counts,n)
        totals['wrong']+=apply(method,counts,n)!=truth
        totals['false_singleton']+=counts[1]==1 and not truth
    surge=[min(i.bit_count(),1+int(i.bit_count()==3)) for i in range(8)]
    assert apply(method,surge,3) and not label(surge)
    assert totals['wrong']==0
    print(json.dumps(dict(transfer=totals,surge_served=surge,
                          surge_accepted=apply(method,surge,3),surge_actually_qualified=label(surge)),indent=2))
