"""Minimax diagnosis of a disputed release with one possibly erroneous human answer."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-179'))
from discovery import step,trial,TRAIN
W=list(product(range(2),range(3),range(2))) # detector, mandate (A,AB,AC), display transposition
ALL=(1<<len(W))-1
def allow(a,b,c,m):return a and (1,b,c)[m]
def display(m,r):return 3-m if r and m else m
def sensor(p):
    return tuple((v,y^int(p and i//2==2)) for i,(v,y) in enumerate(TRAIN))
def read(p,a):
    return trial(sensor(p),(1,1,a))[-1]
def truth(w,test):
    p,m,r=w
    if test=='fixture':return read(p,0)
    if test=='trace':return r
    src,b,c=test
    return allow(1,int(b),int(c),display(m,r) if src=='V' else m)
def initial(w):
    p,m,r=w
    # Archived assay read zero on the previously accepted case, B=0,C=1.
    a=1^p
    assert read(p,a)==0
    return allow(a,0,1,display(m,r))
def mask(fn):return sum(int(bool(fn(w)))<<i for i,w in enumerate(W))
def update(state,ones,y,noisy):
    zero,used=state
    match=ones if y else ALL^ones
    return zero&match,(used&match)|((zero & (ALL^match)) if noisy else 0)
START=update((ALL,0),mask(initial),0,True)
TESTS=['fixture','trace','V00','V01','V10','G00','G01','G10']
META={t:(mask(lambda w:truth(w,t)),t[0] in 'VG',3 if t=='fixture' else 2 if t=='trace' else 4 if t[0]=='G' else 1) for t in TESTS}
def goal(w,name):
    p,m,r=w
    if name=='owner':return p
    if name=='human':return 3*p+m
    if name=='display':return 3*p+display(m,r)
    if name=='mandate':return m
    raise ValueError
def solve(tests,name,start=START,maxbudget=32):
    labels={i:goal(w,name) for i,w in enumerate(W)}
    @lru_cache(None)
    def terminal(active):
        vals={labels[i] for i in range(len(W)) if active>>i&1}
        return vals.pop() if len(vals)==1 else None
    @lru_cache(None)
    def rec(state,b):
        label=terminal(state[0]|state[1])
        if label is not None:return ('answer',label)
        for t in tests:
            bits,noisy,cost=META[t]
            if cost>b:continue
            children=[update(state,bits,y,noisy) for y in range(2)]
            if state in children:continue
            replies={}
            for y,v in enumerate(children):
                if not (v[0]|v[1]):continue
                ans=rec(v,b-cost)
                if ans is None:break
                replies[y]=ans
            else:return(t,replies)
        return None
    for b in range(maxbudget+1):
        tree=rec(start,b)
        if tree is not None:return b,tree
    return None,None

def evaluate(tree,w,name):
    # Independent physical execution with either no slip or any one slip in
    # the initial complaint or a subsequent fallible source.
    records=[]
    for slip in range(-1,20):
        y=initial(w)^int(slip==0)
        if y!=0:continue
        node=tree;n=0;cost=0;taken=[]
        while node[0]!='answer':
            t,branches=node
            r=truth(w,t);noisy=META[t][1]
            if noisy:n+=1;r^=int(n==slip)
            taken.append(t);cost+=META[t][2];node=branches[str(r)]
        assert node[1]==goal(w,name)
        records.append((cost,taken))
    return records

def main():
    configs={'all':TESTS,'no_ground':[t for t in TESTS if t[0]!='G'],
             'no_trace':[t for t in TESTS if t!='trace'],
             'vignettes_and_fixture':[t for t in TESTS if t=='fixture' or t[0]=='V'],
             'only_ground':[t for t in TESTS if t=='fixture' or t[0]=='G']}
    out={}
    for config,tests in configs.items():
        out[config]={}
        for g in ('owner','display','human'):
            b,tree=solve(tests,g);row={'cost':b}
            if tree:
                tree=json.loads(json.dumps(tree))
                trials=[v for w in W for v in evaluate(tree,w,g)]
                assert max(v[0] for v in trials)==b
                row['first']=tree[0]
                if config=='all':Path(g+'-policy.json').write_text(json.dumps(tree,indent=2))
            out[config][g]=row
    Path('diagnosis.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':main()
