"""Counterexample-guided inference of finite state machines from resettable physical experiments."""
from itertools import product
from pathlib import Path
import json
from functools import lru_cache
from learner import synth,execute

def step(table,state,x):return table[2*state+x]
def machine(output):
    return tuple((min(2,s+1) if x else 0,output(s,x)) for s,x in product(range(3),range(2)))
TRAIN=machine(lambda s,x:int(s==2 and x==0))
def trial(table,word):
    s=0;out=[]
    for x in word:
        s,b=step(table,s,x);out.append(b)
    return tuple(out)
def equivalent(a,b):
    seen=set();stack=[(0,0)]
    while stack:
        s,t=stack.pop()
        if (s,t) in seen:continue
        seen.add((s,t))
        for x in range(2):
            s1,y=step(a,s,x);t1,z=step(b,t,x)
            if z!=y:return False
            stack.append((s1,t1))
    return True

class Investigator:
    def __init__(self,real,suffixes=((0,),(1,))):
        self.real=real
        self.experiments=tuple(suffixes)
        self.cache={():()};self.paid=[];self.counterexamples=[]
    def read(self,word):
        if word not in self.cache:
            response=trial(self.real,word)
            self.paid.append(word)
            for i in range(1,len(word)+1):self.cache[word[:i]]=response[:i]
        return self.cache[word]
    def fit(self):
        # State hypotheses are experiment-response signatures of access histories.
        E=list(self.experiments);S=[()]
        def row(p):return tuple(self.read(p+e)[len(p):] for e in E)
        while True:
            reps={}
            for p in S:reps.setdefault(row(p),p)
            new=next((p+(x,) for p in S for x in range(2) if row(p+(x,)) not in reps),None)
            if new is not None:S.append(new);continue
            extension=None
            for p in S:
                r=reps[row(p)]
                for x in range(2):
                    rp,rr=row(p+(x,)),row(r+(x,))
                    if rp!=rr:
                        extension=(x,)+next(e for i,e in enumerate(E) if rp[i]!=rr[i]);break
                if extension:break
            if extension:E.append(extension);continue
            ids={v:i for i,v in enumerate(reps)}
            table=tuple((ids[row(p+(x,))],self.read(p+(x,))[-1]) for p in reps.values() for x in range(2))
            # Bounded validation, no equivalence oracle: use all binary words through length four.
            counter=None
            for n in range(1,5):
                for w in product(range(2),repeat=n):
                    if trial(table,w)!=self.read(w):counter=w;break
                if counter:break
            if counter is None:break
            self.counterexamples.append(counter)
            S.extend(counter[:k] for k in range(1,len(counter)+1) if counter[:k] not in S)
        self.experiments=tuple(E);self.table=table;return table
    def cost(self):
        return dict(resets=len(self.paid),reads=sum(map(len,self.paid)),counterexamples=self.counterexamples,
                    suffixes=self.experiments,states=len(self.table)//2)
def main():
    parent=Investigator(TRAIN);m=parent.fit()
    assert equivalent(m,TRAIN)
    artifact=json.dumps({'suffixes':parent.experiments,'table':m}).encode()
    Path('child-image.json').write_bytes(artifact)
    events=[];aggregate=[]
    for mask in range(64):
        real=machine(lambda s,x:(mask>>(2*s+x))&1)
        saved=json.loads(Path('child-image.json').read_bytes())
        new=Investigator(real,tuple(map(tuple,saved['suffixes'])))
        reset=Investigator(real)
        for agent in (new,reset):assert equivalent(agent.fit(),real)
        events.append(dict(mask=mask,inherited=new.cost(),reset=reset.cost()))
        aggregate.append(new.cost()['reads']-reset.cost()['reads'])
    tasks={}
    for name,goal in [('A',(0,1,0,1)),('both',(0,0,0,1)),('different',(0,1,1,0))]:
        d,tree=synth((m,),goal,6,transit=step)
        tree=json.loads(json.dumps(tree));rows=[execute(tree,TRAIN,z,2,step) for z in range(4)]
        assert tuple(row[0] for row in rows)==goal
        tasks[name]=dict(depth=d,tree=tree,reads=[r[1] for r in rows])
    out=dict(parent=parent.cost(),size=len(artifact),tasks=tasks,
             mean_read_change=sum(aggregate)/64,win=sum(v<0 for v in aggregate),
             tie=aggregate.count(0),loss=sum(v>0 for v in aggregate),variants=events)
    Path('discovery.json').write_text(json.dumps(out,indent=2))
    print(out['parent'],out['size'],{k:v['reads'] for k,v in tasks.items()},[out[k] for k in ('mean_read_change','win','tie','loss')])
if __name__=='__main__':main()
