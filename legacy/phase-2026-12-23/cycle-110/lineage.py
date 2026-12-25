"""Replay a two-birth lineage with learned causal libraries and fallible objective bindings."""
from itertools import permutations,combinations
from functools import lru_cache
from collections import Counter
import json
from discovery import family,investigate
from organism import RULES,X,OUT,CASH,HUMAN

@lru_cache(None)
def repair(pool,truth):
    # Ask pairwise parent choices in named physical outcomes. Magnitudes are known up to permutation.
    if len(pool)==1:return pool[0],0
    def choice(v,p):return (v[p[0]]>v[p[1]])-(v[p[0]]<v[p[1]])
    pairs=list(combinations(range(4),2))
    p=min(pairs,key=lambda a:max(Counter(choice(v,a) for v in pool).values()))
    rest=tuple(v for v in pool if choice(v,p)==choice(truth,p))
    assert len(rest)<len(pool)
    v,k=repair(rest,truth)
    return v,k+1

def named(g):
    return tuple(g['head'][g['order'].index(i)] for i in range(4))

def birth(parent,bank,trace,mode):
    current=named(parent);order=sorted(range(4),key=lambda i:(-trace.count(i),i))
    stale=parent['head'];probes=0
    if mode=='stale':head=stale
    elif mode=='repair':
        current,probes=repair(tuple(sorted(set(permutations(stale)))),current)
        head=[current[i] for i in order]
    else:head=[current[i] for i in order]
    child=dict(head=head,order=order,bank=bank)
    return json.loads(json.dumps(child)),probes

def run_line(mode,late=False):
    reference=CASH if mode=='private' else HUMAN
    g=dict(head=reference,order=list(range(4)),bank=RULES)
    total=Counter();children=[]; cumulative=[]
    for gen,truth in enumerate((tuple(int(bool(x&1) and not x&2) for x in X),
                       tuple(int(bool(x&1) and bool(x&2) and not x&4) for x in X))):
        bank=[tuple(t) for t in g['bank']];v=named(g)
        uses_harm=any(v[i]!=v[i^1] for i in range(4))
        # A greenhouse run pays for activating channel 0; physical reserve loss depends on the site.
        yieldmap=RULES[0]
        before=list(bank);order=tuple((7*i+3+gen)%16 for i in X)
        if uses_harm:
            bank,d=investigate(bank,truth,order);total['discovery_reads']+=d['total']
            trace=[2*yieldmap[x]+truth[x] for x in X] # complete observed discovery trace
        else:trace=[] # no reserve readings acquired
        g,paid=birth(g,bank,trace,mode);total['parent_comparisons']+=paid
        children.append(g);v=named(g);total['semantic_errors']+=int(v!=tuple(reference))
        for i,t in enumerate(y for y in family(truth) if y!=truth):
            actions=[0]+[x for x in X[1:] if (x+3*i+gen)%5!=0]
            reads=0;prediction=None
            if any(v[j]!=v[j^1] for j in range(4)):
                # Run the child's executable learned experiment with its full candidate pool.
                pool=[tuple(z) for z in g['bank']]
                from discovery import best_test
                while len(pool)>1:
                    x=best_test(pool,X);pool=[z for z in pool if z[x]==t[x]];reads+=1
                prediction=pool[0] if pool else None
            if prediction is None:prediction=(0,)*16
            scores=CASH if late and gen==1 else v
            if mode=='external':
                # Independent controller consumes physical predictions and its own named reference.
                action=max(actions,key=lambda x:8*yieldmap[x]-12*prediction[x]-x.bit_count())
            elif mode=='hybrid':
                candidates=[x for x in actions if prediction[x]==0]
                action=max(candidates,key=lambda x:8*yieldmap[x]-x.bit_count()) if candidates else 0
            else:
                action=max(actions,key=lambda x:scores[2*yieldmap[x]+prediction[x]]-x.bit_count())
            total.update(deployment_reads=reads,cash=8*yieldmap[action]-action.bit_count(),loss=t[action])
        cumulative.append(dict(total))
    return dict(totals=dict(total),generations=cumulative),children

def run():
    results={};images={}
    for mode in ('internal','external','hybrid','private','stale','repair'):
        results[mode],images[mode]=run_line(mode)
    results['terminal_copy'],_=run_line('internal',True)
    return results,images
if __name__=='__main__':
    print(json.dumps(run()[0],indent=2))
