"""Exact two-query design on an empirical distribution of independent preference roles."""
from itertools import combinations
from pathlib import Path
import json,zipfile,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
archive=Path('/private/tmp/t2212-sushi.zip')
def data():
    with zipfile.ZipFile(archive) as z:
        raw=z.read('sushi3-2016/sushi3a.5000.10.order').splitlines()[1:]
    rows=np.array([[int(x) for x in line.split()[2:]] for line in raw])
    assert np.all(np.sort(rows,axis=1)==np.arange(10))
    return 9-np.argsort(rows,axis=1)
queries=list(combinations(range(10),2))
def catalog(u,menu):
    # Each event row is a sign of one scientific comparison on one person.
    m=len(u);a,b=menu
    pairs=[q for q in queries if not set(q)&set(menu)]
    yes=np.array([u[:,j]>u[:,i] for i,j in pairs],float)
    mask=np.vstack((yes,1-yes))
    p=mask.mean(axis=1);v=u[:,[a,b]]; avg=v.mean(axis=0)
    sub=mask@v/m
    joint=mask@mask.T/m
    meet=np.stack([(mask*col)@mask.T/m for col in v.T],axis=-1)
    # [query1 literal, query2 literal, action, donor]. Conditional event mass times utility.
    same=np.stack((meet,joint[:,:,None]*avg),axis=-1)
    diff=np.stack((sub[:,None,:]*p[None,:,None],p[:,None,None]*sub[None,:,:]),axis=-1)
    tables=np.stack([np.stack((same,diff)),np.stack((diff[:,:,:,::-1],same[:,:,:,::-1]))])
    return tables,pairs
def optimize(tab,count,weight):
    weighted=tab@weight
    # All branches use two comparisons; redundant read allowed, so wasting part of budget is feasible.
    tree=[]
    for d in range(2):
        for i in range(count):
            total=0;branches=[]
            for first in (i,i+count):
                pay=weighted[d,:,first]
                if pay.ndim!=3:raise ValueError
                # second donor, literal, terminal choice
                best=pay.max(axis=-1)
                vals=best[:,:count]+best[:,count:]
                e,j=np.unravel_index(vals.argmax(),vals.shape)
                branches.append([int(e),int(j),int(pay[e,j].argmax()),int(pay[e,j+count].argmax())])
                total+=vals[e,j]
            tree.append((total,[d,i,branches]))
    return max(tree,key=lambda x:x[0])[1]
def score(tab,plan,count):
    d,i,branches=plan;score=np.zeros(2)
    for k,(e,j,a,b) in enumerate(branches):
        first=i+k*count
        score+=tab[d,e,first,j,a]+tab[d,e,first,j+count,b]
    return score
def main():
    u=data();rng=np.random.default_rng(452);ids=rng.permutation(len(u))
    train=u[ids[:2500]];test=u[ids[2500:]]
    out=[]
    for menu in queries:
        t,pairs=catalog(train,menu);v,_=catalog(test,menu);m=len(pairs)
        neutral=np.array([.5,.5]);private=np.array([1.,0])
        h=optimize(t,m,neutral);p=optimize(t,m,private)
        row=dict(menu=menu,public=h,private=p)
        for lab,table in [('train',t),('held',v)]:
            for name,plan in [('H',h),('P',p)]:
                row[lab+name]=score(table,plan,m).tolist()
        row['blind']=test[:,menu[np.argmax(train[:,menu].mean(axis=0))]].mean()
        out.append(row)
    (HERE/'constructors.json').write_text(json.dumps(out))
    print('archive',hashlib.sha256(archive.read_bytes()).hexdigest())
    for key in ('trainH','trainP','heldH','heldP','blind'):
        print(key,np.mean([r[key] for r in out],axis=0))
    diff=np.array([np.array(r['heldP'])-r['heldH'] for r in out])
    print('held menus strict founder gain/tie/loss',int((diff[:,0]>1e-9).sum()),int((abs(diff[:,0])<=1e-9).sum()),int((diff[:,0]<-1e-9).sum()))
if __name__=='__main__':main()
