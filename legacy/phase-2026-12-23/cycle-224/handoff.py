"""Compile a late choice of two learned investigation procedures, exactly."""
from functools import lru_cache
from itertools import product
from fractions import Fraction as F
from pathlib import Path
import json
P=Path(__file__).resolve().parent
Y=(0,150,300,450,550,700,850,1000)
records=json.loads((P.parent/'cycle-223/counts.json').read_text())
worlds=list(product((0,1),repeat=8))
def index(s):return sum(v<<(7-i) for i,v in enumerate(s))
train={index(s):a for s,a,_ in records if a}
test={index(s):b for s,_,b in records if b}

def fit(wts,objective):
    weights=Y if objective=='recipient' else tuple(1000-y for y in Y)
    def grow(pool,unread,k):
        pay=[sum(wts[w]*worlds[w][i]*weights[i] for w in pool) for i in range(8)]
        offer=pay.index(max(pay))
        best=(pay[offer],{'offer':offer})
        if k:
            for i in unread:
                groups=[[w for w in pool if worlds[w][i]==v] for v in (0,1)]
                if not all(groups):continue
                children=[grow(g,unread-{i},k-1) for g in groups]
                total=sum(c[0] for c in children)
                if total>best[0]:best=(total,{'q':i,'next':[c[1] for c in children]})
        return best
    return grow(sorted(wts),set(range(8)),2)[1]
def execute(tree,w):
    used=[]
    while 'q' in tree:
        i=tree['q'];used.append(i);tree=tree['next'][worlds[w][i]]
    return tree['offer'],used

def compile_menu(scope,outputs,weights,post):
    # A bit mask represents the set of worlds still possible after observations.
    masks=[sum(1<<w for w in scope if worlds[w][i]) for i in range(8)]
    root=sum(1<<w for w in scope)
    targets=[[sum(1<<w for w in scope if outputs[w][g]==v) for v in range(8)] for g in (0,1)]
    @lru_cache(None)
    def tail(mask,g):
        if any((mask&m)==mask for m in targets[g]):return (0,None)
        return min((1+max(tail(a,g)[0],tail(b,g)[0]),i)
                   for i,m in enumerate(masks) if (a:=mask&m) and (b:=mask^a))
    @lru_cache(None)
    def mass(mask):return sum(n for w,n in weights.items() if mask>>w&1)
    @lru_cache(None)
    def prepare(mask):
        if max(tail(mask,g)[0] for g in (0,1))<=post:return (0,0,None)
        options=[]
        for i,m in enumerate(masks):
            a=mask&m;b=mask^a
            if a and b:
                aa,bb=prepare(a),prepare(b)
                options.append((1+max(aa[0],bb[0]),mass(mask)+aa[1]+bb[1],i))
        return min(options)
    depth,cost,_=prepare(root)
    def run(w,g):
        mask=root;pre=[]
        while (i:=prepare(mask)[2]) is not None:
            pre.append(i);mask&=masks[i] if worlds[w][i] else ~masks[i]
        late=[]
        while (i:=tail(mask,g)[1]) is not None:
            late.append(i);mask&=masks[i] if worlds[w][i] else ~masks[i]
        v=next(v for v,m in enumerate(targets[g]) if mask&m==mask)
        return v,pre,late
    return depth,run
if __name__=='__main__':
    rules=[fit(train,g) for g in ('founder','recipient')]
    (P/'rules.json').write_text(json.dumps(rules,indent=2)+'\n')
    rules=json.loads((P/'rules.json').read_text())
    outputs=[[execute(t,w)[0] for t in rules] for w in range(256)]
    out={'rules':{},'frontiers':{}}
    for g,t in enumerate(rules):
        x=[(execute(t,w)[0],w,n) for w,n in test.items()]
        out['rules'][g]=[str(F(sum(n*worlds[w][i]*v[i] for i,w,n in x),sum(test.values())))
                          for v in [tuple(1000-y for y in Y),Y]]
    for name,scope in [('training_support',list(train)),('intervals',[w for w,s in enumerate(worlds) if '101' not in ''.join(map(str,s)).strip('0') and sum(1 for i,b in enumerate(s) if b and (i==0 or not s[i-1]))<=1]),('unrestricted',list(range(256)))]:
        vals=[]
        for post in (0,1,2):
            depth,run=compile_menu(scope,outputs,train,post)
            for w,g in product(scope,range(2)):
                v,pre,late=run(w,g);assert v==outputs[w][g] and len(pre)<=depth and len(late)<=post
            covered=[w for w in test if w in scope];N=sum(test[w] for w in covered)
            stats=[str(F(sum(test[w]*len(run(w,0)[1]) for w in covered),N))]
            stats +=[str(F(sum(test[w]*len(run(w,g)[2]) for w in covered),N)) for g in (0,1)]
            vals.append(dict(post=post,pre=depth,test_coverage=N,means=stats))
        out['frontiers'][name]=vals
    out['naive_union_max']=max(len(set(execute(rules[0],w)[1]+execute(rules[1],w)[1])) for w in range(256))
    (P/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))
