"""Infer latent distinctions using active experiments, with a finite conformance check."""
from collections import deque
from functools import lru_cache
from itertools import permutations
from teaching import machine,episode,equivalent,A,product,json,Path
from witnesses import targeted
def learn(target,initial=((),),suite_builder=None):
    E=list(initial);cache={};work=0;failures=[]
    def ask(w):
        nonlocal work
        if w not in cache:
            seq=episode(target,w);work+=len(w)
            for j,o in enumerate(seq):cache[w[:j]]=o
        return cache[w]
    while True:
        def row(w):return tuple(ask(w+e) for e in E)
        acc=[()];idx={row(()):0};tr=[]
        for s in acc:
            edges=[]
            for a in A:
                w=s+(a,);key=row(w)
                if key not in idx:idx[key]=len(acc);acc.append(w)
                edges.append(idx[key])
            tr.append(edges)
        hypothesis=tr,[ask(s) for s in acc]
        limit=4-len(acc)+1
        fail=None
        # Inspect signatures after short extensions of every access word, including the empty extension.
        if suite_builder is not None:
            for tested in suite_builder(hypothesis):
                ask(tested)
                pred=episode(hypothesis,tested)
                for i in range(len(tested)+1):
                    if pred[i]!=ask(tested[:i]):fail=tested[:i];break
                if fail is not None:break
        else:
            for length in range(limit+1):
                for w in (p+tail+e for p in acc for tail in product(A,repeat=length) for e in E):
                    if episode(hypothesis,w)[-1]!=ask(w):fail=w;break
                if fail is not None:break
        if fail is None:break
        old=len(E)
        for i in range(len(fail)):
            suffix=fail[i:]
            if suffix not in E:E.append(suffix)
        assert len(E)>old
        failures.append(fail)
    assert equivalent(hypothesis,target)
    return dict(model=hypothesis,work=work,tests_cached=len(cache),failures=failures,suffixes=E,states=len(acc))
def start_mutant(word):
    base=machine('H');trans=[r.copy() for r in base[0]];out=list(base[1]);s=0
    for i,sym in enumerate(word):
        out.append((s,s));r=base[0][s].copy()
        s=r[sym];r[sym]=2+i+1 if i+1<len(word) else 1-s
        trans.append(r)
    # Move the transient initial state to the actual initial address.
    perm=[2,0,1,*range(3,len(trans))]
    return [[perm.index(k) for k in trans[j]] for j in perm],[out[j] for j in perm]
def main():
    H=machine('H')
    for prefix in product(A,repeat=2):
        M=start_mutant(prefix)
        for word in product(A,repeat=3):
            assert (episode(M,word)!=episode(H,word))==(word[:2]==prefix)
    source=targeted(0,(0,1),True);fit=learn(source)
    inherited=tuple(map(tuple,fit['suffixes']));rows=[]
    for order in permutations(A):
        rewritten=[[row[i] for i in order] for row in source[0]],source[1]
        a=learn(rewritten);b=learn(rewritten,inherited)
        rows.append(dict(order=order,reset=a['work'],inherited=b['work'],reset_failures=len(a['failures']),inherited_failures=len(b['failures'])))
    print('source',fit,'work',sum(z['reset'] for z in rows),sum(z['inherited'] for z in rows),'wins',sum(z['reset']>z['inherited'] for z in rows))
    Path('refinement.json').write_text(json.dumps(dict(source=fit,transfer=rows),indent=2)+'\n')
if __name__=='__main__':main()
