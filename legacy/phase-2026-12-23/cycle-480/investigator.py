"""Construct and execute sequential investigators with no borrowing."""
from functools import cache
from itertools import combinations
import json
import numpy as np
from batch import reference,identify,HERE

def solve(rows,cols,mode='safe',probes=1,benchmark=None,rectangular=False,want_envelope=False,full_read=False):
    from itertools import permutations,product
    states=list(product(range(4),repeat=4) if rectangular else permutations(range(4)))
    info=tuple(tuple(rows[t][f] for t in w for f in range(5)) for w in states)
    n=len(states)
    gain=tuple(tuple(125000-row[5*j+cols[j]] for j in range(4)) for row in info)
    base=tuple(benchmark) if benchmark is not None else (0,)*n
    @cache
    def actions(w,mask,budget,cash):
        out=[]
        for j in range(4):
            if mask&(1<<j):continue
            vals=[gain[i][j] for i in w]
            if (min(vals)<0 if mode=='safe' else min(vals)<-cash):continue
            groups={}
            for i,v in zip(w,vals):groups.setdefault(v,[]).append(i)
            children=[(tuple(ids),mask|1<<j,budget,cash+v) for v,ids in groups.items()]
            out.append((('serve',j),children))
        if budget:
            # No direct measurement of the service quantity on that port.
            for j in range(4):
                if mask&1<<j:continue
                for f in range(5):
                    if full_read:
                        by_value={}
                        for i in w:by_value.setdefault(info[i][5*j+f],[]).append(i)
                        if len(by_value)>1:
                            out.append((('level',j,f),[(tuple(v),mask,budget-1,cash) for v in by_value.values()]))
                        continue
                    if f==cols[j]:continue
                    yes=tuple(i for i in w if info[i][5*j+f]>125000)
                    if not yes or len(yes)==len(w):continue
                    no=tuple(i for i in w if i not in yes)
                    out.append((('assay',j,f),[(no,mask,budget-1,cash),(yes,mask,budget-1,cash)]))
        return out

    # First maximize the guaranteed margin. A second pass maximizes the sum of
    # margins subject to that common floor (local lexicographic optima need not do so).
    @cache
    def floor(w,mask,budget,cash):
        stop=min(cash-base[i] for i in w)
        return max([stop]+[min(floor(*sub) for sub in children) for _,children in actions(w,mask,budget,cash)])
    root=(tuple(range(n)),0,probes,0)
    cutoff=floor(*root)
    @cache
    def optimize(w,mask,budget,cash):
        terminal=[cash-base[i] for i in w]
        best=(sum(terminal),0,0,('stop',),[]) if min(terminal)>=cutoff else None
        for move,children in actions(w,mask,budget,cash):
            if any(floor(*sub)<cutoff for sub in children):continue
            subs=[optimize(*sub) for sub in children]
            harm=sum(gain[i][move[1]]<0 for i in w) if move[0]=='serve' else 0
            reads=len(w) if move[0]!='serve' else 0
            candidate=(sum(s[0] for s in subs),sum(s[1] for s in subs)-harm,sum(s[2] for s in subs)-reads,move,children)
            if best is None or candidate[:3]>best[:3]:best=candidate
        return best
    rootval=optimize(*root)
    def build(state):
        w,mask,budget,cash=state
        _,_,_,move,ch=optimize(*state)
        if not ch:return list(move)
        if move[0]=='serve':
            edges={str(sub[3]-cash):build(sub) for sub in ch}
        elif move[0]=='level':
            edges={str(info[sub[0][0]][5*move[1]+move[2]]):build(sub) for sub in ch}
        else:edges={str(i):build(sub) for i,sub in enumerate(ch)}
        return [*move,edges]
    tree=build(root)
    # Actual executor sees previously returned values, never the candidate index.
    final=[]
    for i in range(n):
        cash=bad=reads=0; node=tree
        while node[0]!='stop':
            j=node[1]
            if node[0]=='serve':
                v=gain[i][j];cash+=v;bad+=v<0;assert cash>=0
            else:
                reads+=1;v=info[i][5*j+node[2]] if node[0]=='level' else int(info[i][5*j+node[2]]>125000)
            node=node[-1][str(v)]
        final.append([cash,bad,reads])
    assert min(r[0]-v for r,v in zip(final,base))==cutoff
    assert [sum(r[0]-v for r,v in zip(final,base)),-sum(r[1] for r in final),-sum(r[2] for r in final)]==list(rootval[:3])
    # Hindsight upper envelope: permit a different safe feasible plan to be
    # selected for each evaluation world, still enforcing safe actions at all nodes.
    @cache
    def envelope(w,mask,budget,cash):
        wins={i:cash for i in w}
        for _,children in actions(w,mask,budget,cash):
            for sub in children:
                for i,val in envelope(*sub).items():wins[i]=max(wins[i],val)
        return wins
    return dict(floor=cutoff,tree=tree,final=final,
                envelope=[envelope(*root)[i] for i in range(n)] if mode=='safe' or want_envelope else None)

def run():
    ids,table,freq=reference()
    jobs=[]
    for t in range(0,len(ids)-3,4):
        group=ids[t:t+4]
        rows=[table[i] for i in group]
        for cols in combinations(range(5),4):
            safe=solve(rows,cols)
            frozen=solve(rows,cols,'private',benchmark=[r[0] for r in safe['final']])
            universal=solve(rows,cols,'private',benchmark=safe['envelope'])
            p=solve(rows,cols,'private')
            noinfo=solve(rows,cols,'private',0)
            jobs.append(dict(group=group,cols=cols,safe=safe,private=p,reference_comparison=frozen,
                             all_safe_comparison=universal,no_assay=noinfo))
    return jobs
if __name__=='__main__':
    jobs=run()
    (HERE/'policies.json').write_text(json.dumps(jobs,separators=(',',':')))
    print(json.dumps(dict(jobs=len(jobs),maximin_better=sum(j['private']['floor']>j['safe']['floor'] for j in jobs),
        science_adds_private_floor=sum(j['private']['floor']>j['no_assay']['floor'] for j in jobs),
        universal_positive=sum(j['all_safe_comparison']['floor']>0 for j in jobs),
        universal_weak_more=sum(j['all_safe_comparison']['floor']==0 and any(r[0]>v for r,v in zip(j['all_safe_comparison']['final'],j['safe']['envelope'])) for j in jobs),
        reference_positive=sum(j['reference_comparison']['floor']>0 for j in jobs),
        reference_weak_more=sum(j['reference_comparison']['floor']==0 and any(r[0]>s[0] for r,s in zip(j['reference_comparison']['final'],j['safe']['final'])) for j in jobs))))
