"""Identify rewiring by experiments, then independently test the inferred machine against a four-state cap."""
from itertools import permutations,combinations
from collections import deque
from teaching import episode,equivalent,product,Path,json,A,machine
from witnesses import targeted
from refine import learn

def blueprint(M):
    tr,out=M;n=len(tr)
    access={0:()};todo=deque([0])
    while todo:
        s=todo.popleft()
        for a,t in enumerate(tr[s]):
            if t not in access:access[t]=access[s]+(a,);todo.append(t)
    def last(s,w):
        for a in w:s=tr[s][a]
        return out[s]
    E=[()];pairs=[(s,t) for s,t in combinations(range(n),2) if out[s]==out[t]]
    while pairs:
        pool=[w for d in range(1,n) for w in product(A,repeat=d)]
        e=min(pool,key=lambda w:(-sum(last(s,w)!=last(t,w) for s,t in pairs)/len(w),w))
        E.append(e);pairs=[(s,t) for s,t in pairs if last(s,e)==last(t,e)]
    suite={p+v+e for p in access.values() for d in range(4-n+2) for v in product(A,repeat=d) for e in E}
    # Reading along an entire trace covers each prefix. Only maximal words require reset.
    return sorted((w for w in suite if not any(len(v)>len(w) and v[:len(w)]==w for v in suite)),key=lambda w:(len(w),w))

def main():
    # Serialize a learned source model from active inference rather than transferring its wiring specification.
    source=targeted(0,(0,1),True)
    srcfit=learn(source)
    fitted=srcfit['model']
    hypotheses=[]
    for order in permutations(A):
        M=[[r[a] for a in order] for r in fitted[0]],fitted[1]
        if not any(equivalent(M,h) for h in hypotheses):hypotheses.append(M)
    suites=[blueprint(h) for h in hypotheses]
    pool=sorted({w for suite in suites for w in suite},key=lambda w:(len(w),w))
    predictions=[[tuple(episode(h,w)) for h in hypotheses] for w in pool]
    def trial(M):
        cache={};work=0
        def ask(w):
            nonlocal work
            if w not in cache:
                seq=episode(M,w);work+=len(w)
                for i in range(len(w)+1):cache[w[:i]]=tuple(seq[:i+1])
            return cache[w]
        remain=list(range(len(hypotheses)))
        while len(remain)>1:
            def key(i):
                groups={}
                for h in remain:
                    k=predictions[i][h];groups[k]=groups.get(k,0)+1
                return (-(len(remain)-max(groups.values()))/max(1,len(pool[i])),len(pool[i]),pool[i])
            i=min(range(len(pool)),key=key)
            assert key(i)[0]<0
            got=ask(pool[i]);remain=[h for h in remain if predictions[i][h]==got]
        diagnosis=work
        if remain:
            j=remain[0]
            if all(ask(w)==tuple(episode(hypotheses[j],w)) for w in suites[j]):
                assert equivalent(hypotheses[j],M)
                return dict(work=work,diagnosis=diagnosis,fallback=False)
        # Full restart is conservative and charges all its trials.
        return dict(work=work+learn(M)['work'],diagnosis=diagnosis,fallback=True)
    rows=[]
    for order in permutations(A):
        M=[[r[a] for a in order] for r in source[0]],source[1]
        rows.append(dict(order=order,**trial(M)))
    reset=[learn(([[r[a] for a in order] for r in source[0]],source[1]),suite_builder=blueprint)['work'] for order in permutations(A)]
    naive=[learn(([[r[a] for a in order] for r in source[0]],source[1]),tuple(map(tuple,srcfit['suffixes'])),blueprint)['work'] for order in permutations(A)]
    outside=trial(targeted(1,(2,1),True))
    Path('transport.json').write_text(json.dumps(dict(distinct=len(hypotheses),source_work=srcfit['work'],
        trials=rows,outside=outside,matched_reset=reset,matched_suffixes=naive),indent=2)+'\n')
    print('matched',sum(reset),sum(naive));print(len(hypotheses),sum(r['work'] for r in rows),min(r['work'] for r in rows),max(r['work'] for r in rows),outside)
if __name__=='__main__':main()
