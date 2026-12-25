"""Independent raw-row optimizer, reversible history, and indistinguishable archives."""
import json
from fractions import Fraction as F
from functools import cache
from itertools import combinations,product
from pathlib import Path
import numpy as np
from learning import HERE,x,label,fit,hold,initial,new,features,collect,compile_rule,threshold
def binary_history(ids):
    records=np.column_stack([x[ids],label[ids]]).astype(np.uint8)
    packed=np.packbits(records.reshape(-1))
    restored=np.unpackbits(packed)[:17*len(ids)].reshape(-1,17)
    assert np.array_equal(restored,records)
    return packed
def raw_check(ids,depth,k):
    # Integer bit masks of actual specimen indices, with no table of moment counts.
    masks=[sum(1<<j for j,i in enumerate(ids) if x[i,s]) for s in range(16)]
    positive=sum(1<<j for j,i in enumerate(ids) if label[i])
    @cache
    def best(group,d):
        positives=(group&positive).bit_count()
        value=max(0,positives-k*(group.bit_count()-positives))
        if d:
            for mask in masks:
                a=group&mask
                if a and a!=group:value=max(value,best(a,d-1)+best(group^a,d-1))
        return value
    return best((1<<len(ids))-1,depth)
def check_scores():
    archive=json.loads((HERE/'results.json').read_text())
    checked=0
    for budget,entry in archive.items():
        for name,row in entry['cases'].items():
            ids=initial if name.startswith('initial') else fit
            assert raw_check(ids,int(budget),1 if 'private' in name else 2)==row['optimum']
            checked+=1
    return checked
def make_cube():
    neg,pos=[{tuple(map(int,x[i])):int(i) for i in fit if label[i]==cls} for cls in (0,1)]
    for js in combinations(range(16),3):
        for common in sorted(neg.keys() & pos.keys()):
            cube=[]
            for signs in product((0,1),repeat=3):
                full=list(common)
                for j,b in zip(js,signs):full[j]=b
                if tuple(full) not in neg:break
                cube.append((sum(signs)%2,neg[tuple(full)]))
            if len(cube)==8:
                groups=[[pos[common]]+[i for parity,i in cube if parity==k] for k in (0,1)]
                assert all(np.array_equal(a,b) for a,b in zip(collect(groups[0],2),collect(groups[1],2)))
                assert any(not np.array_equal(a,b) for a,b in zip(collect(groups[0],3),collect(groups[1],3)))
                opts=[raw_check(g,3,2) for g in groups]
                assert sorted(opts)==[0,1]
                return dict(sensors=js,common=common,cohorts=groups,optimal_signed_gain=opts)
    raise ValueError('No supported witness')
def signed_collision():
    grouped={}
    for i in fit:
        key=tuple(map(int,x[i]))
        grouped.setdefault(key,[[],[]])[label[i]].append(int(i))
    shared=[(k,v) for k,v in sorted(grouped.items()) if v[0] and v[1]]
    assert len(shared)>=2
    chosen=shared[:2]
    anchors=[v[0][0] for k,v in chosen]
    cohorts=[anchors+2*[v[0][0],v[1][0],v[1][0]] for k,v in chosen]
    basis=[collect(g,3) for g in cohorts]
    assert np.array_equal(basis[0][0],basis[1][0])
    assert not np.array_equal(basis[0][1],basis[1][1])
    j=next(i for i,(a,b) in enumerate(zip(chosen[0][0],chosen[1][0])) if a!=b)
    gains=[sum(1 if label[i] else -1 for i in g if x[i,j]==chosen[0][0][j]) for g in cohorts]
    assert gains==[1,-1]
    return dict(cohorts=cohorts,gate=j,private_gains=gains,uses_repeated_records=True)
def diagnose(witness):
    groups=witness['cohorts']
    examples=[(i,g) for g,rows in enumerate(groups) for i in rows if label[i]==0]
    @cache
    def design(samples):
        labels={v for _,v in samples}
        if len(labels)==1:return 0,labels.pop()
        best=(99,None)
        for j in range(16):
            sets=[tuple((i,v) for i,v in samples if x[i,j]==b) for b in (False,True)]
            if not all(sets):continue
            (n,lo),(m,hi)=map(design,sets)
            if 1+max(n,m)<best[0]:best=1+max(n,m),(j,lo,hi)
        return best
    depth,tree=design(tuple(examples))
    assert depth==3
    trials=correct=0
    for ref,truth in examples:
        node=tree
        while isinstance(node,tuple):
            j,lo,hi=node
            node=hi if x[ref,j] else lo
        assert node==truth
        # Authorize the positive signature only in the world in which it is uncontested.
        allowed=witness['optimal_signed_gain'][node]>0
        for specimen in groups[truth]:
            matched=tuple(x[specimen].astype(int))==tuple(witness['common'])
            approve=matched and allowed
            optimal=matched and witness['optimal_signed_gain'][truth]>0
            correct+=int(approve==optimal)
            trials+=1
    assert correct==trials
    return dict(worst_reads=depth,tree=tree,reference_service_pairs=trials)
if __name__=='__main__':
    packed=binary_history(initial)
    (HERE/'packed-history.bin').write_bytes(packed.tobytes())
    (HERE/'sensor.json').write_text(json.dumps(dict(thresholds=threshold.tolist(),initial_n=len(initial),
                                      feature_order='row-major 2x2 blocks',marker='odd digit')))
    restored=np.unpackbits(np.frombuffer((HERE/'packed-history.bin').read_bytes(),dtype=np.uint8))[:17*len(initial)].reshape(-1,17)
    keys=features(3)
    # Old sensor outcomes are read from the serialized bits; no old image is revisited.
    totals=np.array([restored[:,js].all(axis=1).sum() for js in keys],dtype=int)
    positives=np.array([restored[restored[:,-1]==1][:,js].all(axis=1).sum() for js in keys],dtype=int)
    delta_s,delta_t=collect(new,3)
    s=3*positives-2*totals+delta_s
    t=totals+delta_t
    rebuilt=[compile_rule(keys,v,3)[0] for v in (s,(2*s+t)//3)]
    archive=json.loads((HERE/'results.json').read_text())['3']['cases']
    assert rebuilt==[archive['child_protective']['optimum'],archive['child_private']['optimum']]
    out=dict(optima_verified=check_scores(),raw_archive_bytes=packed.nbytes,
             parity_witness=make_cube(),upgraded_from_raw=rebuilt)
    out["signed_witness"]=signed_collision()
    out["diagnostic"]=diagnose(out["parity_witness"])
    print(json.dumps(out,indent=2))
