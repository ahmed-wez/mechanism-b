"""Relational mandate diagnostics, exact decision trees, and a held-out image service."""
from itertools import product,permutations
from functools import cache
from collections import Counter
import json
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

worlds=list(product(range(2),repeat=3))
ops=[(s,k) for s in ('wire','charter','service') for k in range(5)]
def observations(world,double):
    w,m,b=world
    # Named roles 0 and 1 alternate; role 2 always protected in canonical coordinates.
    law={m,2}
    mapping=[1,0,3,2,4] if w and double else [1,0,2,3,4] if w else list(range(5))
    effective=tuple(int(i in law) for i in mapping)
    row=[]
    for s,k in ops:
        if s=='wire': row.append(int(mapping[k]!=k))
        elif s=='charter':row.append(int(k in law)^b)
        else:row.append(effective[k]^b)
    return tuple(row),effective

def compile_tree(rows,targets,allowed,budget):
    @cache
    def fit(group,remaining):
        counts=Counter(targets[i] for i in group)
        label,n=counts.most_common(1)[0]
        best=(len(group)-n,0,('act',label))
        if remaining and n<len(group):
            for q in allowed:
                a=tuple(i for i in group if not rows[i][q])
                b=tuple(i for i in group if rows[i][q])
                if a and b:
                    ea,ca,ta=fit(a,remaining-1)
                    eb,cb,tb=fit(b,remaining-1)
                    candidate=(ea+eb,ca+cb+len(group),(q,ta,tb))
                    if candidate[:2]<best[:2]:best=candidate
        return best
    return fit(tuple(range(len(rows))),budget)
def invoke(tree,row):
    count=0
    while tree[0]!='act':
        tree=tree[1+row[tree[0]]]
        count+=1
    return tree[1],count

X,y=load_digits(return_X_y=True)
order=np.random.default_rng(354).permutation(len(y))
train=order[:1060];test=order[1360:]
clf=LogisticRegression(C=10,max_iter=1000).fit(X[train]/16,y[train])
tokens=clf.predict(X[test]/16)
def measure(world,program,double,roles):
    row,target=observations(world,double)
    rule,n=invoke(program,row)
    # Encoded digit groups are permuted after optical recognition.
    first,second,third,fourth=roles
    table={k:k for k in range(10)}
    if world[0]:
        table[first],table[second]=second,first
        if double:table[third],table[fourth]=fourth,third
    displayed=np.array([table[i] for i in tokens])
    release=~np.isin(displayed,[roles[k] for k in range(4) if rule[k]])
    harm=np.isin(y[test],[roles[world[1]],third])
    good=int(sum(release&~harm));bad=int(sum(release&harm))
    return [int(rule==target),n,good,bad,good-8*bad-n]

def evaluate(program,double,roles):
    return np.mean([measure(w,program,double,roles) for w in worlds],axis=0).tolist()
def case(double,roles):
    rows,targets=zip(*(observations(w,double) for w in worlds))
    allowed=range(len(ops)); plans={}
    for name,qs,goal,budget in [('joint',allowed,targets,4),('no_inquiry',[],targets,4),
        ('two_reads',allowed,targets,2),('one_read',allowed,targets,1),
        ('separate_only',range(10),targets,4),('reference_only',range(5,15),targets,4),
        ('wire_only',range(5),targets,4),('cause',allowed,[w[:2] for w in worlds],4)]:
        e,c,tree=compile_tree(rows,goal,qs,budget)
        if name=='cause':
            def translate(t):
                if t[0]=='act':return ('act',observations((*t[1],0),double)[1])
                return (t[0],translate(t[1]),translate(t[2]))
            tree=translate(tree)
        plans[name]=dict(errors=e,expected_reads=c/8,tree=tree,service=evaluate(tree,double,roles))
    return plans

parent=case(False,(8,9,3,2))
fresh=case(True,(1,7,4,6))
frozen=json.loads(json.dumps(parent['joint']['tree']))
# Restore tuple payloads after actual wire-format transfer.
def decode(t):
    if t[0]=='act':return ('act',tuple(t[1]))
    return (t[0],decode(t[1]),decode(t[2]))
frozen=decode(frozen)
if __name__=='__main__':
    print(json.dumps(dict(parent=parent,fresh=fresh,transferred_on_fresh=evaluate(frozen,True,(1,7,4,6)),
        rebound_on_single=evaluate(frozen,False,(1,7,4,6)),ops=ops,accuracy=int(sum(tokens==y[test]))),indent=2))
