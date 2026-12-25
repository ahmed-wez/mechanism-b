"""Exact per-task tradeoff between separate origins and unexpressed capability."""
from pathlib import Path
from itertools import product
from collections import Counter
import json
import hashlib

def pareto(points):
    result={}
    for origins,misses in sorted(points):
        if not result or misses<min(result.values()):
            result[origins]=misses
    return set(result.items())

def merge(a,b):
    return pareto((i+k,j+l) for i,j in a for k,l in b)

def frontier(children,root,labels,root_absent=False):
    def solve(node):
        by_state=[]
        descendants=[solve(c) for c in children[node]]
        for state in (0,1):
            if labels[node]==1 and not state:
                by_state.append(set())
                continue
            options={(0,int(state==1 and labels[node]==0))}
            for below in descendants:
                child_choices={(o+int(state==0 and s==1),m) for s in (0,1) for o,m in below[s]}
                options=merge(options,child_choices)
            by_state.append(options)
        return by_state
    baseline,positive=solve(root)
    if root_absent:return baseline
    return pareto(baseline|{(o+1,m) for o,m in positive})

def steiner(parent,labels):
    paths=[]
    for n,v in labels.items():
        if v!=1:continue
        path=[n]
        while parent[path[-1]] is not None:
            path.append(parent[path[-1]])
        paths.append(path)
    if not paths:return 0
    shared=set.intersection(*(set(p) for p in paths))
    ancestor=next(n for n in paths[0] if n in shared)
    span=set.union(*(set(p[:p.index(ancestor)+1]) for p in paths))
    return sum(labels[n]==0 for n in span)

def check():
    parent={0:None,1:0,2:0,3:1,4:1}
    children={n:[i for i in parent if parent[i]==n] for n in parent}
    for lab in product((-1,0,1),repeat=5):
        labels=dict(enumerate(lab))
        possible=set()
        for z in product((0,1),repeat=5):
            if any(v==1 and not z[i] for i,v in labels.items()):continue
            starts=sum(z[i] and (p is None or not z[p]) for i,p in parent.items())
            hidden=sum(z[i] and v==0 for i,v in labels.items())
            possible.add((starts,hidden))
        assert frontier(children,0,labels)==pareto(possible)

def run():
    check()
    base=Path(__file__).resolve().parents[1]/'cycle-196'
    ledger,outcomes,replay=[json.loads((base/k).read_text()) for k in ('ledger.json','outcomes.json','replay.json')]
    all_runs={}
    for name,record in ledger.items():
        agents=record['agents']
        parent={n:a['parent'] for n,a in agents.items()}
        children={n:[j for j in parent if parent[j]==n] for n in parent}
        assert len([v for v in parent.values() if v is None])==1
        def height(n):
            chain={n}
            while parent[n] is not None:
                n=parent[n]
                assert n not in chain
                chain.add(n)
            return len(chain)-1
        depths=[height(n) for n in parent]
        conditions={}
        for scoring in ('delivered','completed_only'):
            joint={(0,0)}
            one_origin_total=0
            rows={}
            summary=Counter()
            for task in replay[name]['tasks']:
                labels={}
                for n,a in agents.items():
                    status=outcomes[name].get(n,{}).get(task)
                    val=1 if status=='resolved' else (
                        0 if status=='unresolved' or (scoring=='delivered' and a['submitted'] is not None) else -1)
                    labels[n]=val
                    if val==1:assert task in a['solved']
                f=frontier(children,'initial',labels)
                cost=steiner(parent,labels)
                active=int(1 in labels.values())
                assert (active,cost) in f
                one_origin_total+=cost
                joint=merge(joint,f)
                branches=None
                if active and labels['initial']!=1:
                    # Conditional hypothesis: root truly lacks this task's trait.
                    # Each disjoint founding branch with any success needs an origin.
                    occupied=set()
                    for n,val in labels.items():
                        if val!=1:continue
                        while parent[n]!='initial':n=parent[n]
                        occupied.add(n)
                    branches=len(occupied)
                    assert branches==min(o for o,_ in frontier(children,'initial',labels,True))
                    summary.update({'active_unexpressed_at_root':1,'min_origins_if_absent_at_root':branches})
                count=Counter(labels.values())
                summary.update({'successes':count[1],'negative':count[0],'unknown':count[-1],'active_tasks':active})
                rows[task]={'one_origin_misses':cost,'frontier':sorted(f),'negative':count[0],
                            'unknown':count[-1],'positive':count[1],'root':labels['initial'],
                            'min_origins_if_root_absent':branches}
            assert (summary['active_tasks'],one_origin_total) in joint
            conditions[scoring]=dict(counts=summary,one_origin_per_task_min_misses=one_origin_total,
                                     no_misses_min_origins=min(o for o,m in joint if m==0),
                                     global_frontier=sorted(joint),tasks=rows)
        all_runs[name]=dict(nodes=len(parent),depth=max(depths),conditions=conditions)
    return dict(inputs={k:hashlib.sha256((base/k).read_bytes()).hexdigest() for k in ('ledger.json','outcomes.json','replay.json')},runs=all_runs)
if __name__=='__main__':print(json.dumps(run(),indent=2))
