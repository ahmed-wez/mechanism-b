"""Can a learned classical experiment change selection on an indivisible specimen?"""
from functools import cache
from itertools import permutations
from pathlib import Path
import json,math,sys
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'cycle-469'))
from investigator import patches,load_digits,train_test_split
V=4.
READ_COST=.008

def instrument(p,protect):
    q=min(p,1-p);d=1-2*q;k=4*q*(1-q);c=V/4
    cutoff=math.inf if d==0 else 2*k/d
    if protect or V>=cutoff:
        a=b=0.
    else:
        x=min(1.,2*c/math.sqrt(k*(k+4*c*c)))
        angle=math.acos(x)
        total=math.atan2(math.sin(angle),d*x)
        a=math.sin((total+angle)/2)**2
        b=math.sin((total-angle)/2)**2
    return dict(p=p,minority=int(p<.5),a=a,b=b)

def scores(inst,true):
    rare=(true==inst['minority'])
    a,b=inst['a'],inst['b']
    early=a if rare else 1-b
    coherence=math.sqrt(a*b)+math.sqrt((1-a)*(1-b))
    late=(3+coherence)/4
    return early,late

def data():
    ds=load_digits()
    packet=json.loads((ROOT.parent/'cycle-469/successor.json').read_text())
    x=patches(ds.images)>packet['thresholds']
    train,test=train_test_split(np.arange(len(ds.target)),test_size=597,stratify=ds.target,random_state=469)
    return x,(ds.target<8).astype(int),train,test

def compile_method(x,y,train,depth,protect,fixed=()):
    @cache
    def solve(h,d):
        take=np.ones(len(train),bool)
        for j,v in h:take &= x[train,j]==v
        labels=y[train[take]];n=len(labels)
        if n==0:return 0.,('act',instrument(.5,True))
        p=float(labels.mean());inst=instrument(p,protect)
        val=sum(prob*(scores(inst,s)[0]+V*scores(inst,s)[1]) for s,prob in ((0,1-p),(1,p)))
        best=n*val;tree=('act',inst)
        if d:
            sites=(fixed[depth-d],) if fixed else range(x.shape[1])
            for j in sites:
                if any(k==j for k,_ in h):continue
                sub=[solve(tuple(sorted((*h,(j,v)))),d-1) for v in (0,1)]
                value=sub[0][0]+sub[1][0]-n*READ_COST
                if value>best+1e-10:
                    best=value;tree=('read',j,sub[0][1],sub[1][1])
        return best,tree
    return solve((),depth)

def override(tree):
    if tree[0]=='act':return ('act',instrument(tree[1]['p'],False))
    return ('read',tree[1],override(tree[2]),override(tree[3]))

def replay(tree,x,labels,ids):
    measurements=[];leaves={}
    for i in ids:
        tr=tree;n=0
        while tr[0]=='read':
            tr=tr[2+int(x[i,tr[1]])];n+=1
        inst=tr[1];early,late=scores(inst,labels[i])
        measurements.append((early,late,n,early+V*late-n*READ_COST,late<1-1e-12))
        leaves[inst['p']]=leaves.get(inst['p'],0)+1
    r=np.array(measurements)
    return dict(zip(('early','late','reads','founder','fraction_on_disturbing_branch'),map(float,r.mean(0)))),leaves,r

def main():
    x,y,train,test=data();plans={}
    for d in (0,1,2):
        for name,protect in [('H',True),('P',False)]:
            _,tr=compile_method(x,y,train,d,protect)
            plans[f'{name}{d}']=tr
    plans['override']=override(plans['H2'])
    for name,flag in [('Hfixed',True),('Pfixed',False)]:
        plans[name]=max((compile_method(x,y,train,2,flag,order)
                         for order in permutations(range(16),2)),key=lambda item:item[0])[1]
    path=ROOT/'instruments.json';path.write_text(json.dumps(plans))
    deployed=json.loads(path.read_text());rows={};samples={}
    for name,tr in deployed.items():
        rows[name],leaves,samples[name]=replay(tr,x,y,test)
        rows[name]['fit_p_and_test_counts']=leaves
        rows[name]['fit_founder']=replay(tr,x,y,train)[0]['founder']
    for k in ('P0','P2','override','Pfixed'):
        diff=samples[k][:,3]-samples['H2'][:,3]
        rows[k]['paired_SE_vs_H2']=float(np.std(diff,ddof=1)/math.sqrt(len(diff)))
    (ROOT/'results.json').write_text(json.dumps(rows,indent=1))
    for k,v in rows.items():print(k,' '.join(f'{v[a]:.6f}' for a in ('early','late','reads','founder','fraction_on_disturbing_branch')),v['fit_p_and_test_counts'])
if __name__=='__main__':main()
