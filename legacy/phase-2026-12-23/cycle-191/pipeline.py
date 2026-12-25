"""Re-use experimental observations when a successor rejects its inherited model family."""
from migration import Path,json,A,episode,equivalent,targeted,blueprint
from itertools import permutations,product
class Lab:
    def __init__(self,target):
        self.target=target;self.cache={};self.work=0
    def ask(self,w):
        if w not in self.cache:
            obs=episode(self.target,w);self.work+=len(w)
            for i in range(len(obs)):self.cache[w[:i]]=tuple(obs[:i+1])
        return self.cache[w]
def reset_fit(lab):
    E=[()]
    while True:
        def key(w):return tuple(lab.ask(w+e)[-1] for e in E)
        acc=[()];idx={key(()):0};tr=[]
        for prefix in acc:
            row=[]
            for a in A:
                w=prefix+(a,);k=key(w)
                if k not in idx:idx[k]=len(acc);acc.append(w)
                row.append(idx[k])
            tr.append(row)
        m=tr,[lab.ask(p)[-1] for p in acc]
        fail=None
        for k in range(4-len(acc)+2):
            for w in (p+v+e for p in acc for v in product(A,repeat=k) for e in E):
                if episode(m,w)[-1]!=lab.ask(w)[-1]:fail=w;break
            if fail is not None:break
        if fail is None:return m
        old=len(E)
        for i in range(len(fail)):
            if fail[i:] not in E:E.append(fail[i:])
        assert len(E)>old
def transfer(seed,target):
    lab=Lab(target);models=[]
    for pi in permutations(A):
        m=[[r[a] for a in pi] for r in seed[0]],seed[1]
        if not any(equivalent(m,x) for x in models):models.append(m)
    suites=[blueprint(m) for m in models];pool=set().union(*map(set,suites))
    survivors=list(range(len(models)))
    while len(survivors)>1:
        def cost(w):
            counts={}
            for i in survivors:
                ans=tuple(episode(models[i],w));counts[ans]=counts.get(ans,0)+1
            return (-(len(survivors)-max(counts.values()))/max(1,len(w)),len(w),w)
        w=min(pool,key=cost);obs=lab.ask(w)
        survivors=[i for i in survivors if tuple(episode(models[i],w))==obs]
    if survivors:
        i=survivors[0]
        if all(lab.ask(w)==tuple(episode(models[i],w)) for w in suites[i]):
            return models[i],dict(total=lab.work,fallback=False)
    spent=lab.work
    m=reset_fit(lab);direct=Lab(target);reset_fit(direct)
    return m,dict(total=lab.work,fallback=True,pre_rejection=spent,discard_and_restart=spent+direct.work)
def main():
    source=json.loads(Path('parent.json').read_bytes())
    target1=[[r[a] for a in (1,3,0,2)] for r in source[0]],source[1]
    results=[]
    for i,t in enumerate([target1,targeted(1,(2,1),True)]):
        m,row=transfer(source,t);assert equivalent(m,t)
        blob=json.dumps(m);source=json.loads(blob)
        lab=Lab(t);assert equivalent(reset_fit(lab),t)
        row['direct']=lab.work;results.append(row)
    Path('pipeline.json').write_text(json.dumps(results,indent=2)+'\n');print(results)
if __name__=='__main__':main()
