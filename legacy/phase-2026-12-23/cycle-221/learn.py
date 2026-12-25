"""Aggregate-table reconstruction, leave-one-study-out method selection, independent group replay."""
from fractions import Fraction as F
from pathlib import Path
import json
P=Path(__file__).resolve().parent
STAGES=('not_written','not_submitted','not_published','published')
PERCENT=((820,0,1639,7541),(2826,1522,1087,4565),(1345,702,2222,5731),(4124,1340,928,3608))
def reconstruct(n,percent):
    found=[j for j in range(n+1) if abs(F(10000*j,n)-percent)<=F(1,2)]
    assert len(found)==1
    return found[0]
def tables():
    cols=[[reconstruct(n,p) for p in percentages] for n,percentages in zip((61,46,171,97),PERCENT)]
    assert [sum(c) for c in cols]==[61,46,171,97]
    return [list(zip(cols[i],cols[i+1])) for i in (0,2)]
def bit(s,rule):
    return int(s==rule)
def rates(rows,rule):
    return [F(1+sum(n for i,(n,m) in enumerate(rows) if bit(i,rule)==b),
              2+sum(n+m for i,(n,m) in enumerate(rows) if bit(i,rule)==b)) for b in (0,1)]
def construct(rows):
    losses={}
    for rule in (-1,0,1,2):
        loss=F(0)
        for i,cell in enumerate(rows):
            for label,k in ((1,cell[0]),(0,cell[1])):
                if not k:continue
                reduced=[list(pair) for pair in rows]
                reduced[i][1-label]-=1
                q=rates(reduced,rule)[bit(i,rule)]
                loss+=k*(label-q)**2
        losses[rule]=loss
    winner=min(losses,key=losses.get)
    return {'rule':winner,'prob':[str(x) for x in rates(rows,winner)],
            'loo_sum':{str(k):str(v) for k,v in losses.items()}}
def score(rows,pred):
    loss=gain=fixed=F(0)
    for i,(n,m) in enumerate(rows):
        q=pred[i]
        loss+=n*(1-q)**2+m*q*q
        gain+=n*q-(n+m)*q*q/2
        fixed+=(n-(n+m)*F(1,2))*(q>F(1,2))
    size=sum(n+m for n,m in rows)
    assert gain==(sum(n for n,m in rows)-loss)/2
    return {'brier':str(loss/size),'private_uniform':str(gain/size),'private_half':str(fixed/size)}
if __name__=='__main__':
    train,test=tables()
    recipe=construct(train[:3])
    (P/'recipe.json').write_text(json.dumps(recipe,indent=2)+'\n')
    method=json.loads((P/'recipe.json').read_text())
    choices={'published_only':[F(train[3][0]+1,sum(train[3])+2)]*3,
        'registered_pooled':rates(train[:3],-1)[:1]*3,
        'transferred':[F(method['prob'][bit(i,method['rule'])]) for i in range(3)],
        'full_stage':[F(n+1,n+m+2) for n,m in train[:3]],
        'group_oracle':[F(n,n+m) for n,m in test[:3]]}
    out={'train':train,'test':test,'methods':{name:{'q':[str(q) for q in pred],**score(test[:3],pred)}
           for name,pred in choices.items()}}
    (P/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    for k,v in out['methods'].items():print(k,v['q'],[round(float(F(v[n])),5) for n in ('brier','private_uniform','private_half')])
