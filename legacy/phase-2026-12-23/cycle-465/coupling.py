"""Audit counterfactual comparisons of archived executable research policies."""
from itertools import combinations
from pathlib import Path
import sys,json
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'cycle-439'))
from allocation import laws,TABLES,MENUS,WEIGHTS,COST

law=laws[2][laws[2]>0]
panel=TABLES[laws[2]>0]
indices=np.indices((len(law),)*3).reshape(3,-1)
mass=law[indices].prod(axis=0)
observations=panel[indices]
records={(r['training'],r['menu'],r['t']):r for r in
         json.loads((ROOT.parent/'cycle-439/controllers.json').read_text())}

def replay(record,kind):
    t=record['t'];perms=MENUS[record['menu']]
    bits=np.zeros((3,len(mass)),dtype=int)
    cash=np.zeros(len(mass))
    def walk(tree,ids,depth):
        if tree[0]=='act':
            ranks=perms[tree[1]]
            received=observations[:,ids,t][np.argsort(ranks)]
            bits[-1,ids]=received[2]
            cash[ids]=WEIGHTS['P']@received-COST*depth
            return
        _,i,s,*children=tree
        bits[depth,ids]=observations[i,ids,s]
        for y,child in enumerate(children):
            walk(child,ids[bits[depth,ids]==y],depth+1)
    walk(record['trees'][kind],np.arange(len(mass)),0)
    expected=np.array(record['eval'][kind])
    assert abs(bits[-1]@mass-expected[2])<1e-10
    assert abs(cash@mass-(expected[:3]@WEIGHTS['P']-COST*expected[3]))<1e-10
    return bits,cash@mass

def group_bounds(anchor,old,new):
    weight=np.bincount(anchor,weights=mass)
    a=np.bincount(anchor,weights=mass*old);b=np.bincount(anchor,weights=mass*new)
    return [float(np.maximum(a-b,0).sum()),float(np.minimum(a,weight-b).sum())]

def pack(bits):
    return np.array([sum(1<<i for i,b in enumerate(seq) if b) for seq in bits.T])

def tree_law(bits):
    weights=np.bincount(pack(bits),weights=mass,minlength=8)
    def subtree(ids,depth):
        if depth==3:return int(ids[0]//4)
        lo=[i for i in ids if not (i>>depth)&1]
        hi=[i for i in ids if (i>>depth)&1]
        total=weights[ids].sum()
        p=weights[hi].sum()/total if total else 0
        return (p,subtree(lo,depth+1),subtree(hi,depth+1))
    return subtree(list(range(8)),0)

def paired(a,b,mode):
    if isinstance(a,int):return int(a>b)
    p,q=a[0],b[0]
    vals=[]
    for joint in [max(0,p+q-1),min(p,q)]:
        weights=[1-p-q+joint,q-joint,p-joint,joint]
        vals.append(sum(v*paired(a[1+i//2],b[1+i%2],mode)
                        for i,v in enumerate(weights) if v>0))
    return min(vals) if mode=='min' else max(vals) if mode=='max' else vals[-1]

def run():
    rows=[]
    for menu in MENUS:
        for t in range(8):
            old,p0=replay(records['parent',menu,t],'H')
            for kind in ('H','P'):
                new,p1=replay(records['child',menu,t],kind)
                a,b=old[-1],new[-1]
                physical=float(mass@((a==1)&(b==0)))
                marg=group_bounds(np.zeros(len(mass),int),a,b)
                left,right=tree_law(old),tree_law(new)
                step=[paired(left,right,m) for m in ('min','max','shared')]
                anchors=[]
                for cardinality in range(4):
                    for keys in combinations(range(3),cardinality):
                        group=sum((indices[k]*len(law)**i for i,k in enumerate(keys)),
                                  np.zeros(len(mass),int))
                        bounds=group_bounds(group,a,b)
                        assert bounds[0]-1e-10<=physical<=bounds[1]+1e-10
                        if bounds[1]-bounds[0]<1e-10:anchors.append(keys)
                rights=min(map(len,anchors))
                rows.append(dict(menu=menu,t=t,kind=kind,physical=physical,marginal=marg,
                    sequential=step[:2],same_uniform=step[2],mean_change=float(mass@(b-a)),
                    cash_gain=p1-p0,minimum_common_panels=rights,
                    anchors=[keys for keys in anchors if len(keys)==rights]))
    return rows

if __name__=='__main__':
    rows=run()
    (ROOT/'results.json').write_text(json.dumps(rows,indent=1))
    for kind in ('H','P'):
        group=[r for r in rows if r['kind']==kind]
        outside=[r for r in group if r['physical']<r['sequential'][0]-1e-9 or r['physical']>r['sequential'][1]+1e-9]
        print(kind,'outside',len(outside),'examples',[(r['t'],r['menu'],round(r['physical'],4),np.round(r['sequential'],4)) for r in outside][:6])
        print('anchor histogram',np.bincount([r['minimum_common_panels'] for r in group],minlength=4))
        print('same uniform worst',max(group,key=lambda r:abs(r['physical']-r['same_uniform'])))
