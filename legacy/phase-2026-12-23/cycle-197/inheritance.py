"""Relaunch a successor from scientific statistics, independently optimize, and replay."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys,json
import numpy as np
from study import load,criterion
def unpack(row):return sum(int(v)<<i for i,v in enumerate(row))
def build(records,goal):
    @lru_cache(None)
    def search(items,depth):
        c=[0]*10
        for j in items:
            mask,d,w=records[j];c[d]+=w
        n=sum(c);pos=sum(v for i,v in enumerate(c) if criterion(i,goal))
        best=(min(pos,n-pos),0);tree=c
        if depth:
            for i in range(16):
                l=tuple(j for j in items if not (records[j][0]>>i&1));r=tuple(j for j in items if records[j][0]>>i&1)
                if not l or not r:continue
                a,t=search(l,depth-1);b,u=search(r,depth-1)
                value=(a[0]+b[0],a[1]+b[1]+n)
                if value<best:best=value;tree=[i,t,u]
        return best,tree
    return search(tuple(range(len(records))),3)[1]
def predict(tree,word,goal):
    depth=0
    while len(tree)!=10:
        i,l,r=tree;tree=r if word>>i&1 else l;depth+=1
    return int(2*sum(v for i,v in enumerate(tree) if criterion(i,goal))>sum(tree)),depth
def main(path):
    (x,d),(test,y)=load(path);words=[unpack(z) for z in test]
    ss=json.loads(Path('choices.json').read_text());summary=[]
    for rec in ss:
        seed,n=rec['seed'],rec['n'];training=np.random.default_rng(197000+seed).permutation(len(x))[:n]
        count=Counter((unpack(x[j]),int(d[j])) for j in training)
        encoded=json.dumps([[m,d,w] for (m,d),w in sorted(count.items())],separators=(',',':'))
        records=json.loads(encoded);r={'seed':seed,'n':n,'packet_bytes':len(encoded)}
        if n==256 and seed==0:Path('science.json').write_text(encoded+'\n')
        old=build(records,'site')
        for goal in ('revision','odd'):
            new=build(records,goal)
            policies={'fixed':(old,'site'),'reread':(old,goal),'replan':(new,goal)}
            outcome={}
            for name,(tree,target) in policies.items():
                answers=[predict(tree,w,target) for w in words]
                a=np.array([v for v,_ in answers]);work=sum(k for _,k in answers)
                outcome[name]=[int(sum(a==criterion(y,goal))),int(sum(a==criterion(y,'site'))),work]
            assert outcome['replan'][0]==rec['tests'][goal]['faithful']['human']
            assert outcome['replan'][2]==rec['tests'][goal]['faithful']['reads']
            r[goal]=outcome
            if n==256 and seed==0:
                expected=json.loads(Path('successor.json').read_text())
                assert new==expected['after_expected' if goal=='revision' else 'after_surprise']
        summary.append(r)
    Path('inheritance.json').write_text(json.dumps(summary,indent=1)+'\n')
    for n in (32,256):
        rows=[r for r in summary if r['n']==n];print(n, min(r['packet_bytes'] for r in rows),max(r['packet_bytes'] for r in rows))
        for goal in ('revision','odd'):
            print(goal,{k:round(sum(r[goal][k][0] for r in rows)/len(rows)/len(y),4) for k in rows[0][goal]})
if __name__=='__main__':main(sys.argv[1])
