"""Design calibration challenges for a relabeled black-box panel and deploy learned inquiries."""
from pathlib import Path
from functools import cache
from itertools import combinations
import json
import numpy as np
import yaml
from sklearn.model_selection import train_test_split
from scipy.optimize import linear_sum_assignment
HERE=Path(__file__).resolve().parent
references=yaml.safe_load((HERE/'gt.yaml').read_text())
ratings=yaml.safe_load((HERE/'labels.yaml').read_text())
items=sorted(references)
workers=sorted(ratings)
y=np.array([references[i] for i in items],dtype=int)
allbits=np.array([[ratings[w][i] for w in workers] for i in items],dtype=int)
rng=np.random.default_rng(478)
order=rng.permutation(len(workers))
old,newpanel=order[:8],order[8:16]
bits=allbits[:,old]
parent,rest=train_test_split(np.arange(len(y)),train_size=48,random_state=478,stratify=y)
fresh,test=train_test_split(rest,train_size=24,random_state=479,stratify=y[rest])
perm=rng.permutation(8)
flips=rng.integers(0,2,8)
coded=bits[:,perm]^flips
replacement=allbits[:,newpanel][:,perm]^flips

def train(x,ids,k,penalty):
    @cache
    def visit(group,left):
        pos=sum(int(y[i]) for i in group)
        score=pos-penalty*(len(group)-pos)
        best=(max(0,score),0,int(score>0))
        if left:
            for j in range(x.shape[1]):
                groups=[tuple(i for i in group if x[i,j]==b) for b in (0,1)]
                if not all(groups):continue
                a,b=[visit(g,left-1) for g in groups]
                option=(a[0]+b[0],a[1]+b[1]-len(group),[j,a[2],b[2]])
                if option[:2]>best[:2]:best=option
        return best
    return visit(tuple(ids),k)[2]

def evaluate(x,ids,tree):
    tp=fp=reads=0
    for i in ids:
        node=tree
        while isinstance(node,list):
            j,lo,hi=node;reads+=1
            node=hi if x[i,j] else lo
        tp+=node*int(y[i]);fp+=node*(1-int(y[i]))
    return dict(tp=tp,fp=fp,reads=reads,positive=int(y[ids].sum()),n=len(ids))

def contexts(matrix,cap=18):
    # Greedy coverage of all pair/polarity distinctions using commissioning items.
    pairs=list(combinations(range(8),2))
    cover=np.array([[int(matrix[i,j]^matrix[i,k]^b) for j,k in pairs for b in (0,1)] for i in parent])
    picked=[];counts=np.zeros(cover.shape[1],dtype=int)
    for _ in range(cap):
        j=max((j for j in range(len(parent)) if j not in picked),
              key=lambda j:tuple(sorted(counts+cover[j])))
        picked.append(j);counts+=cover[j]
    return np.array(parent[picked])

def minimal(matrix,pool,errors,active):
    d=2*errors+1
    patterns=[sum(int(z)<<i for i,z in enumerate(matrix[pool,j])) for j in range(8)]
    full=(1<<len(pool))-1
    masks=[]
    for j,k in combinations(range(8),2):
        if j not in active and k not in active:continue
        diff=patterns[j]^patterns[k]
        masks.extend((diff,full^diff))
    masks=sorted(set(masks),key=int.bit_count)
    for size in range(d,len(pool)+1):
        for sel in combinations(range(len(pool)),size):
            mask=sum(1<<j for j in sel)
            if all((mask&m).bit_count()>=d for m in masks):
                return list(map(int,pool[list(sel)]))
    return None

def decode(legacy,live,rows,e):
    # A complete change of wiring must be a bijection. Verify a common bad-row budget.
    a,b=legacy,live[rows]
    distance=np.count_nonzero(a[:,:,None]!=b[:,None,:],axis=0)
    flipped=len(rows)-distance
    costs=np.minimum(distance,flipped)
    src,dst=linear_sum_assignment(costs)
    flags=(flipped[src,dst]<distance[src,dst]).astype(int)
    restored=live[:,dst]^flags
    bad=np.any(restored[rows]!=a,axis=1)
    return restored if bad.sum()<=e else None

def used(tree):
    return set() if isinstance(tree,int) else {tree[0]}|used(tree[1])|used(tree[2])
def run():
    original=train(bits,parent,2,2)
    pool=contexts(bits)
    inherited=used(original)
    chosen=minimal(bits,pool,1,set(range(8)))
    clean=minimal(bits,pool,0,set(range(8)))
    limited=minimal(bits,pool,1,inherited)
    assert chosen is not None
    packet=dict(items=[items[i] for i in chosen],signatures=bits[chosen].tolist(),tree=original)
    path=HERE/'handoff.json'
    path.write_text(json.dumps(packet))
    inherited_data=json.loads(path.read_text())
    chosen=[items.index(i) for i in inherited_data['items']]
    original=inherited_data['tree']
    templates=np.array(inherited_data['signatures'])
    accepted=0
    for index in chosen:
        for fault in range(256):
            observations=coded.copy()
            observations[index]^=np.array([(fault>>j)&1 for j in range(8)])
            fixed=decode(templates,observations,chosen,1)
            assert fixed is not None and np.array_equal(fixed[test],bits[test])
            accepted+=1
    fixed=decode(templates,coded,chosen,1)
    malformed=decode(templates,replacement,chosen,1)
    alltrain=np.concatenate([parent,fresh])
    scores={}
    plans={}
    for tag,x,ids,depth,c in [('parent',bits,parent,2,2),('uncorrected_handoff',coded,parent,2,2),
                             ('updated_protective',fixed,alltrain,3,2),('updated_private',fixed,alltrain,3,1),
                             ('fresh_only',fixed,fresh,3,2),('updated_two_reads',fixed,alltrain,2,2)]:
        tree=original if tag in ('parent','uncorrected_handoff') else train(x,ids,depth,c)
        scores[tag]=dict(test=evaluate(x,test,tree),fit=evaluate(x,ids,tree))
        plans[tag]=tree
    packet=dict(items=[items[i] for i in chosen],signatures=bits[chosen].tolist(),tree=original)

    return dict(panel=[workers[i] for i in old],pool=[items[i] for i in pool],
                parent_used=sorted(inherited),min_clean=len(clean),min_one_fault=len(chosen),
                active_min=len(limited),fault_trials=accepted,replacement_accepted=malformed is not None,
                calibration_items=packet['items'],scores=scores,plans=plans)
if __name__=='__main__':print(json.dumps(run(),indent=2))
