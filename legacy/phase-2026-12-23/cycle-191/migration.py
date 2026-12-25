"""What can be handed to an upgraded live scientist without resetting its history?"""
from pathlib import Path
from collections import deque,defaultdict
from itertools import product,combinations
import json,sys
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'cycle-190'))
from teaching import machine,episode,A,equivalent
from witnesses import targeted
from refine import learn,start_mutant
from transport import blueprint

def explore(models):
    start=(0,)*len(models);access={start:()};states=[start];tr=[]
    for s in states:
        row=[]
        for a in A:
            nxt=tuple(m[0][v][a] for v,m in zip(s,models))
            if nxt not in access:access[nxt]=access[s]+(a,);states.append(nxt)
            row.append(states.index(nxt))
        tr.append(row)
    return states,tr,access

def minimize(tr,out):
    def groups(keys):
        lookup={};return [lookup.setdefault(k,len(lookup)) for k in keys]
    labels=groups(map(tuple,out))
    while True:
        nxt=groups((labels[i],*(labels[j] for j in row)) for i,row in enumerate(tr))
        if nxt==labels:return labels
        labels=nxt

def combine(models):
    states,tr,access=explore(models)
    out=[tuple(z for m,i in zip(models,s) for z in m[1][i]) for s in states]
    labels=minimize(tr,out)
    reps=[labels.index(i) for i in range(max(labels)+1)]
    return ([[labels[k] for k in tr[i]] for i in reps],[out[i] for i in reps])

def audit_transfer(old,new):
    states,tr,acc=explore([old,new])
    fibers=defaultdict(list)
    for old_s,new_s in states:fibers[old_s].append(new_s)
    # Same final old state, arbitrary shared recent suffix. Seed pairs may start
    # in different old states, which can coalesce during the suffix.
    pairs={(a,b) for a in range(len(states)) for b in range(a+1,len(states)) if states[a][1]!=states[b][1]}
    initial=set(pairs);steps=[]
    while True:
        conf=[(a,b) for a,b in pairs if states[a][0]==states[b][0]]
        steps.append(len(conf))
        if not conf:break
        nxt=set()
        for a,b in pairs:
            for c in A:
                i,j=sorted((tr[a][c],tr[b][c]))
                if states[i][1]!=states[j][1]:nxt.add((i,j))
        if nxt==pairs:break
        assert nxt<=pairs
        pairs=nxt
    witnesses=[]
    for old_s,vals in fibers.items():
        if len(vals)>1:
            witnesses=[acc[(old_s,v)] for v in vals[:2]];break
    return dict(old_states=len(old[0]),new_states=len(new[0]),max_fiber=max(map(len,fibers.values())),
                synchronized_states=len(states),pairs_by_suffix=steps,min_suffix=None if steps[-1] else len(steps)-1,
                witness=witnesses)

def certify(old,new,projection):
    if len(projection)!=len(new[0]) or projection[0]!=0:return False
    for i,k in enumerate(projection):
        if tuple(new[1][i][:len(old[1][k])])!=tuple(old[1][k]):return False
        for a in A:
            if projection[new[0][i][a]]!=old[0][k][a]:return False
    return True

def project(old,new):
    states,_,_=explore([old,new]);p={}
    for k,i in states:
        if i in p and p[i]!=k:return None
        p[i]=k
    return [p[i] for i in range(len(new[0]))]

def main():
    h=machine('H');private=machine('private')
    source=targeted(0,(0,1),True);first=learn(source)
    Path('parent.json').write_text(json.dumps(first['model']))
    parent=json.loads(Path('parent.json').read_bytes())
    # A distinct scientific instrument with changed port order, then a change outside that family.
    order=(1,3,0,2)
    real=[[r[i] for i in order] for r in source[0]],source[1]
    second=learn(real,tuple(map(tuple,first['suffixes'])))
    third=learn(targeted(1,(2,1),True),tuple(map(tuple,second['suffixes'])))
    m1,m2,m3=parent,second['model'],third['model']
    # The beneficiary rule occupies the first two response fields at every stage.
    family=[h,combine([h,m1]),combine([h,m1,m2]),combine([h,m1,m2,m3])]
    certificates=[];transfers=[]
    for i,(old,new) in enumerate(zip(family,family[1:])):
        p=project(old,new);assert certify(old,new,p)
        blob=json.dumps(dict(machine=new,projection=p)).encode()
        file=Path(f'child-{i+1}.json');file.write_bytes(blob)
        child=json.loads(file.read_bytes())
        assert certify(old,child['machine'],child['projection'])
        certificates.append(dict(parent=len(old[0]),child=len(new[0]),edges=4*len(new[0]),bytes=len(blob)))
        transfers.append(audit_transfer(old,new))
    # Independent memory-expansion control: the four-state black-box suite misses
    # a different reachable response in a larger child.
    wrong=start_mutant((0,0,0,0))
    tests=blueprint(h)
    assert all(episode(wrong,w)==episode(h,w) for w in tests)
    assert not equivalent(wrong,h)
    p=[v[0] for v in wrong[1]]
    assert not certify(h,wrong,p)
    simple=audit_transfer(h,private)
    # Lossy history can be bounded for a last-observation sensor.
    last=([[0,1,0,1],[0,1,0,1]],[(0,),(1,)])
    bounded=audit_transfer(h,combine([h,last]))
    result=dict(learning_work=[first['work'],second['work'],third['work']],certificates=certificates,
                migrations=transfers,parity_control=simple,finite_suffix_control=bounded,
                hidden=dict(child_states=len(wrong[0]),tests=len(tests),work=sum(map(len,tests)),witness=[0,0,0,0]))
    Path('results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
if __name__=='__main__':main()
