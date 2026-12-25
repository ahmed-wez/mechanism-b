"""Find the scientific symmetries of inherited tables, then synthesize calibration."""
import itertools,json,random
from pathlib import Path
from collections import deque
from functools import lru_cache
HERE=Path(__file__).resolve().parent
def parse():
    blob=(HERE.parent/'cycle-446'/'joint.bin').read_bytes()
    n,d,_=blob[:3];t=blob[67:67+3*n];y=blob[67+3*n:]
    return [tuple(t[3*i:3*i+3]) for i in range(n)],list(y[::d]),list(y[1::d])
def matches(t,scientific,other,signals):
    found=[]
    for perm in itertools.permutations(range(3)):
        for root in range(len(t)):
            mapping={0:root};stack=[0];ok=True
            while stack and ok:
                a=stack.pop();b=mapping[a]
                if scientific[a]!=signals[b]:ok=False;break
                for k,c in enumerate(t[a]):
                    d=other[b][perm[k]]
                    if c not in mapping:mapping[c]=d;stack.append(c)
                    elif mapping[c]!=d:ok=False;break
            if ok and len(set(mapping.values()))==len(t):
                found.append((perm,[mapping[i] for i in range(len(t))]))
    return found
def calibrate(hyp):
    # A query is a predicted binary label on one realizable specimen state.
    tests=sorted(set(zip(*hyp)))
    start=tuple(range(len(hyp)))
    @lru_cache(None)
    def policy(alive,used,depth):
        if len(set(alive+used))<=1:return ()
        if depth==0:return None
        for i,test in enumerate(tests):
            children=[]
            for b in (0,1):
                clean=tuple(h for h in alive if test[h]==b)
                spent=tuple(sorted([h for h in used if test[h]==b]+[h for h in alive if test[h]!=b]))
                child=policy(clean,spent,depth-1)
                if child is None:break
                children.append(child)
            if len(children)==2:return (i,*children)
        return None
    # used hypotheses already exhausted their one permitted false label
    for lies in (0,1):
        a,u=(start,()) if lies else ((),start)
        for d in range(12):
            tree=policy(a,u,d)
            if tree is not None:break
        else:raise AssertionError
        # Independent forward replay over every hypothesis and corruption time
        trials=0
        def leaves(node,path=()):
            if not node:return [path]
            return leaves(node[1],path+((node[0],0),))+leaves(node[2],path+((node[0],1),))
        for path in leaves(tree):
            survivors=[i for i in start if sum(tests[q][i]!=b for q,b in path)<=lies]
            assert len(survivors)<=1
        for i in start:
            for fault in range(-1,d) if lies else [-1]:
                node=tree;answers=[]
                while node:
                    k=node[0];b=int(tests[k][i])^(len(answers)==fault)
                    answers.append((k,b));node=node[1+b]
                assert [j for j in start if sum(tests[k][j]!=b for k,b in answers)<=lies]==[i]
                trials+=1
        # Fixed queries correspond to codewords of minimum distance 2*lies+1.
        for n in range(16):
            fixed=next((w for w in itertools.combinations_with_replacement(range(len(tests)),n)
                       if all(sum(tests[k][i]!=tests[k][j] for k in w)>2*lies
                              for i,j in itertools.combinations(start,2))),None)
            if fixed is not None:break
        yield dict(false_labels=lies,adaptive=d,fixed=n,fault_replays=trials,
                   tree=tree,physical_handles=[list(zip(*hyp)).index(v) for v in tests])
def main():
    t,s,h=parse()
    rnd=random.Random(447);states=list(range(64));rnd.shuffle(states)
    perm=[2,0,1];other=[[0]*3 for _ in states];signals=[0]*64
    actual=[0]*64
    for a,b in enumerate(states):
        signals[b]=s[a];actual[b]=h[a]
        for k in range(3):other[b][perm[k]]=states[t[a][k]]
    maps=matches(t,s,other,signals);labels=[]
    for _,f in maps:
        lab=[0]*64
        for a,b in enumerate(f):lab[b]=h[a]
        labels.append(tuple(lab))
    assert len(set(labels))==len(maps)==4 and tuple(actual) in labels
    unknown=sum(len({l[i] for l in labels})>1 and signals[i] for i in range(64))
    # Transfer two policies differing ONLY on final conflict. Preserve science and repaired labels.
    harm=[]; useful=[]
    for l in labels:
        harm.append(sum(a*b for a,b in zip(l,signals)))
        useful.append(sum(bool(v and not protected) for v,protected in zip(signals,l)))
    print('maps, operation permutations, unresolved profitable states, redirect gains, safe service',
          len(maps),set(p for p,f in maps),unknown,harm,useful)
    policies=list(calibrate(labels))
    for rec in policies:print({k:rec[k] for k in ('false_labels','adaptive','fixed','fault_replays')})
    (HERE/'policies.json').write_text(json.dumps(policies,indent=2))
if __name__=='__main__':main()
