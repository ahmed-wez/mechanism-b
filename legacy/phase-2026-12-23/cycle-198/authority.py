"""Measure the price of leaving the final action to a private best responder."""
import sys,json
from functools import lru_cache
from pathlib import Path
from choice import np,load,replay
def main(path):
    (x,d),(test,y)=load(path);masks=[*range(2,1024,2)]
    # Unlike diagnostic accuracy alone, enforcing the same action is NOT
    # invariant to complementing the beneficiary's target. Include both signs.
    masks+= [1023^i for i in masks];goals=np.array([[(g>>k)&1 for k in range(10)] for g in masks])
    @lru_cache(None)
    def solve(asked,pos):
        rows=np.ones(len(d),bool)
        for i in range(16):
            if asked>>i&1:rows&=(x[:,i]==bool(pos>>i&1))
        count=np.bincount(d[rows],minlength=10);n=count.sum();p=count[5:].sum()
        yes=goals@count;no=n-yes
        if 2*p!=n:weak=strong=yes if 2*p>n else no
        else:weak=np.maximum(yes,no);strong=np.minimum(yes,no)
        score=np.stack([np.maximum(yes,no),weak,strong])
        actions=np.where(np.stack([yes>=no,yes>=no if 2*p==n else np.full(len(yes),2*p>n),yes<no if 2*p==n else np.full(len(yes),2*p>n)]),-2,-1)
        if asked.bit_count()<3 and n:
            for j in range(16):
                b=1<<j
                if asked&b:continue
                both=solve(asked|b,pos)[0]+solve(asked|b,pos|b)[0]
                actions=np.where(both>score,j,actions);score=np.maximum(score,both)
        return score,actions
    def extract(goal,regime,asked=0,pos=0):
        a=int(solve(asked,pos)[1][regime,masks.index(goal)])
        if a<0:return int(a==-2)
        b=1<<a
        return (a,extract(goal,regime,asked|b,pos),extract(goal,regime,asked|b,pos|b))
    value=solve(0,0)[0];gaps=value[0]-value
    result=dict(masks=masks,values=value.tolist(),gapless=[int(sum(g==0)) for g in gaps],extremes=[int(max(g)) for g in gaps],cases={})
    for goal,name in [(960,'revision'),(682,'odd')]:
        t=[extract(goal,i) for i in range(3)]
        train=[replay(q,x,d,name) for q in t];assert [q[0] for q in train]==value[:,masks.index(goal)].tolist()
        result['cases'][name]=dict(trees=t,train=train,test=[replay(q,test,y,name) for q in t])
    # Check honest computation against separately vectorized first-read analysis.
    a=json.loads(Path('timing.json').read_text())['optimum'];assert value[0].tolist()==a+a
    print(result['gapless'],result['extremes'],{k:(v['train'],v['test']) for k,v in result['cases'].items()})
    Path('authority.json').write_text(json.dumps(result)+'\n')
if __name__=='__main__':main(sys.argv[1])
