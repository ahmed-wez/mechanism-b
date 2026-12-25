"""Build a prospective portable state tag; test live diagnosis and strategic reuse."""
from itertools import permutations,product
from fractions import Fraction as F
from collections import defaultdict,deque
from functools import lru_cache
from migration import Path,json,A,explore,combine,project,equivalent,machine

def groups(old,new):
    states,_,_=explore([old,new])
    out=defaultdict(list)
    for k,j in states:out[k].append(j)
    return dict(out)

def live_planner(new,fibers,can_read,inputs=(0,1)):
    # Each paid read observes current published scientific outputs. Applying a
    # stimulus costs one; those with U=0 leave the beneficiary's parity unchanged.
    # Search all contingent plans with bounded total operations, with a finite belief-space
    # fixed point below used to decide impossibility without guessing a horizon.
    starts=[tuple(sorted(v)) for v in fibers.values()]
    reachable=set(starts);todo=deque(starts);moves={}
    while todo:
        g=todo.popleft();choices=[]
        if can_read:
            split=defaultdict(list)
            for i in g:split[tuple(new[1][i])].append(i)
            if len(split)>1:choices.append(('read',list(map(tuple,split.values()))))
        for a in inputs:choices.append((a,[tuple(sorted({new[0][i][a] for i in g}))]))
        moves[g]=choices
        for _,ss in choices:
            for v in ss:
                if v not in reachable:reachable.add(v);todo.append(v)
    cost={g:0 for g in reachable if len(g)==1};policy={}
    while True:
        ext={}
        for g in reachable-cost.keys():
            plans=[(max(cost[v] for v in ss)+1,str(a),a) for a,ss in moves[g] if all(v in cost for v in ss)]
            if plans:
                c,_,a=min(plans);ext[g]=c;policy[g]=a
        if not ext:break
        cost.update(ext)
    # Execute the generated plan separately for every physically possible actual initial state.
    for group in starts:
        if group not in cost:continue
        for true in group:
            g=group;spent=0
            while len(g)>1:
                a=policy[g];spent+=1
                if a=='read':g=tuple(i for i in g if new[1][i]==new[1][true])
                else:true=new[0][true][a];g=tuple(sorted({new[0][i][a] for i in g}))
            assert g==(true,) and spent<=cost[group]
    return dict(cost=[cost.get(g) for g in starts],beliefs=len(reachable))

def payoff(model):
    # Exact event enumeration, including both common and secondary roles.
    by=defaultdict(lambda:[0,0,0])
    for n in range(1,5):
        for path in product(product(range(2),repeat=3),repeat=n):
            s=h=y=d=0;w=64**(4-n)
            for dd,u,v in path:
                w*=(7 if u==dd else 1)*(3 if v==dd else 1)
                s=model[0][s][2*u+v];h^=u;y^=v;d^=dd
            assert h==model[1][s][0]
            by[s][y]+=w;by[s][2]+=w*(d==h)
    total=sum(sum(vals[:2]) for vals in by.values());common=sum(v[2] for v in by.values())
    safe=private=harm=0
    for s,(n0,n1,_) in by.items():
        h=model[1][s][0];rare=h if n0==n1 else int(n1>n0)
        safe+=(n0,n1)[h];private+=(n0,n1)[rare];harm+=(n0+n1)*(h!=rare)
    return [str(F(i,4*total)) for i in [3*common+safe,3*common+private,harm]]

def main():
    h=machine('H');P=json.loads(Path('parent.json').read_text());family=[h]+[json.loads(Path(f'child-{i}.json').read_text())['machine'] for i in [1,2,3]]
    profiles=[]
    for old,new in zip(family,family[1:]):
        fibers=groups(old,new)
        profiles.append(dict(no_live_read=live_planner(new,fibers,False),live=live_planner(new,fibers,True),payoff=payoff(new)))
    hyps=[]
    for perm in permutations(A):
        M=[[r[a] for a in perm] for r in P[0]],P[1]
        if not any(equivalent(M,m) for m in hyps):hyps.append(M)
    prior=family[1];bank=combine([prior]+hyps)
    fibers=groups(prior,bank);p=project(prior,bank)
    # Store an index inside each fiber. Decode + transition + recode makes it a streaming tag.
    tags={j:k for g in fibers.values() for k,j in enumerate(g)}
    update={(p[j],tags[j],a):tags[nxt] for j,row in enumerate(bank[0]) for a,nxt in enumerate(row)}
    for j,row in enumerate(bank[0]):
        for a,nxt in enumerate(row):
            assert fibers[prior[0][p[j]][a]][update[p[j],tags[j],a]]==nxt
    for m in hyps:assert project(m,bank) is not None
    results=dict(profiles=profiles,registered=len(hyps),bank_states=len(bank[0]),max_tag=max(map(len,fibers.values())),
                 payoff_bank=payoff(bank),baseline=payoff(h),tag_entries=len(update))
    Path('live.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results))
if __name__=='__main__':main()
