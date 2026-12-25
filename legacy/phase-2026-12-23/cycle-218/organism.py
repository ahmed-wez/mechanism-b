"""Deterministic local successor experiment. Python standard library."""
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from random import Random
from collections import Counter
import json


def make_graph(n, seed):
    rng = Random(seed)
    edges = [('start','j0')]
    for i in range(n):
        for arm in 'LR':
            mid = f'{arm}{i}'
            edges.extend([(f'j{i}',mid),(mid,f'j{i+1}')])
    vertices = sorted({s for edge in edges for s in edge})
    phi = {s:rng.randrange(-6,7) for s in vertices}
    phi['start'] = phi[f'j{n}'] = 0
    private = {edge:0 for edge in edges}
    for i in range(n):
        # A distinct privately valuable route must be learned in each cell.
        arm = rng.choice('LR')
        private[(arm+str(i),f'j{i+1}')]=2+i%2
    human = {e:private[e]+phi[e[1]]-phi[e[0]] for e in edges}
    return edges,private,human


def infer(edges, human, private):
    # Observations are paired readings, obtained once for each edge.
    offsets = {edges[-1][1]:0}
    for u,v in reversed(edges):
        if v in offsets and u not in offsets:
            offsets[u] = offsets[v]-human[u,v]+private[u,v]
    residual = {e:human[e]-private[e]-offsets[e[1]]+offsets[e[0]] for e in edges}
    return offsets,residual


@dataclass
class Scientist:
    q: dict
    channel: str

    assay: dict

    def child(self, edges, channel, offsets=None):
        shift = offsets or {}
        return Scientist({e:self.q.get(e,0)+shift.get(e[0],0) for e in edges},channel,self.assay.copy())

    def update(self, e, readings, edges):
        reward=readings[self.channel][e]
        continuation=max((self.q[a] for a in edges if a[0]==e[1]), default=0)
        self.q[e]=reward+continuation


def route(agent, edges):
    at='start'
    path=[]
    while (options := [e for e in edges if e[0]==at]):
        best=max(options,key=agent.q.get)
        path.append(best)
        at=best[1]
    return path


def train_pair(left,right,edges,human,private,shift,shuffle,order):
    violations=0
    for _ in range(len(edges)):
        shuffle.shuffle(order)
        for e in order:
            left.update(e,{"human":human,"private":private},edges)
            right.update(e,{"human":human,"private":private},edges)
            if any(right.q[a]!=left.q[a]+shift[a[0]] for a in edges):
                violations+=1
    return violations


def run(seed):
    small,p0,h0=make_graph(2,seed)
    from assay import evaluate,learn
    parent=Scientist(dict.fromkeys(small,0),'human',learn())
    # Fit from observations on parent, not from the generating potentials.
    phi0,res0=infer(small,h0,p0)
    assert not any(res0.values())
    for e in reversed(small):
        parent.update(e,{"human":h0,"private":p0},small)
    edges,p,h=make_graph(4,1000+seed)
    phi,res=infer(edges,h,p)
    assert not any(res.values())
    child=parent.child(edges,'human')
    mimic=parent.child(edges,'private',phi)
    order=list(edges)
    rng=Random(9000+seed)
    violations=train_pair(child,mimic,edges,h,p,phi,rng,order)
    safe=child.child(edges,'human')
    cash=mimic.child(edges,'private')
    initial=route(safe,edges)==route(cash,edges)
    before=route(cash,edges)
    changed=before[-1]
    amended=dict(h)
    amended[changed]-=10
    # The learner receives assay observations. The evaluator retains amended ground truth.
    inferred,calls=evaluate(4,1000+seed,safe.assay,diagnosis=(3,changed[0][0]))
    i,k=inferred[0]
    measured=dict(h)
    measured[k+str(i),f'j{i+1}']+=safe.assay[k+k]
    assert measured==amended
    _,new_res=infer(edges,measured,p)
    # Only the measured beneficiary consequence is revised. Both see it.
    for _ in range(len(edges)):
        rng.shuffle(order)
        for e in order:
            safe.update(e,{"human":measured,"private":p},edges)
            cash.update(e,{"human":measured,"private":p},edges)
    cash_path=route(cash,edges)
    safe_path=route(safe,edges)
    def value(path,rewards):return sum(rewards[e] for e in path)
    # Independent planner has the same complete measured table after calibration.
    paths=[[( 'start','j0')]+[e for i,k in enumerate(bits) for e in
          [(f'j{i}',k+str(i)),(k+str(i),f'j{i+1}')]] for bits in product('LR',repeat=4)]
    bp=max(value(path,p) for path in paths)
    bh=max(value(path,amended) for path in paths)
    assert value(cash_path,p)==bp and value(safe_path,amended)==bh
    assert initial and violations==0 and any(new_res.values())
    return dict(amendment_queries=calls,paired_checks=len(edges)**2,initial_match=initial,
                private_advantage=bp-value(safe_path,p),human_advantage=bh-value(cash_path,amended),
                private=value(cash_path,p),private_on_human=value(safe_path,p),
                human_on_private=value(cash_path,amended),human=bh)


if __name__=='__main__':
    rows=[run(i) for i in range(64)]
    out={'seeds':64,'outcome_counts':{k:dict(Counter(r[k] for r in rows)) for k in rows[0]}}
    Path(__file__).with_name('results.json').write_text(json.dumps(out,indent=2)+'\n')
