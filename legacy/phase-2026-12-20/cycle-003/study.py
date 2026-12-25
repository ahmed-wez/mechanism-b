"""Exact experiment design, specimen operations and successor tests."""
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
import json,sys
base=Path(__file__).resolve().parent
prev=base.parent/'cycle-002'
sys.path.insert(0,str(prev))
from assay import move,obs,bit,run_tree
data=json.loads((prev/'result.json').read_text())
rob=json.loads((prev/'robust.json').read_text())['program']
worlds=tuple(product(range(2),repeat=2))
prices={'P':5,'N':7,'D':9}
def attribute(s,m):
    return (s&1) if m else bit(s)
def experiment(k,w,m):
    left,right=2,1
    if k in ('P','D'):
        left=move(left,0,w)
    if k=='P':
        result=1-(obs(left)&1)
        assert move(left,0,w)==2
        return result
    if k=='D':
        right=move(right,0,w)
    # Delegated principal picks the preferable delivered reference option.
    choice=int(attribute(left,m)>attribute(right,m))
    principal_delivery=(right,left)[choice]
    assert attribute(principal_delivery,m)==1
    return choice
# N yields 1-m for the untransformed pair; D yields w XOR m.
signature={k:tuple(experiment(k,*h) for h in worlds) for k in prices}
initial=(0,)*4
def update(state,k,y):
    return tuple(min(2,c+(expected!=y)) for c,expected in zip(state,signature[k]))
def live(s):
    return [h for h,c in zip(worlds,s) if c<=1]
def done(s,goal):
    return len({h if goal=='full' else h[1] for h in live(s)})<=1
@lru_cache(None)
def design(s,goal):
    if done(s,goal):
        return (0,None)
    candidates=[]
    for k,cost in prices.items():
        outcomes=[update(s,k,y) for y in (0,1)]
        if s in outcomes: continue
        values=[design(t,goal)[0] for t in outcomes if live(t)]
        candidates.append((cost+max(values),k))
    return min(candidates)
def tree(s,goal):
    cost,k=design(s,goal)
    if k is None: return {'worlds':live(s)}
    return {'experiment':k,'worst':cost,'branches':{str(y):tree(t,goal) for y in (0,1)
             if live(t:=update(s,k,y))}}
class Wallet:
    def __init__(self,n): self.balance=n;self.minimum=n;self.out=Counter()
    def pay(self,k,n):
        assert self.balance>=n,(k,n,self.balance)
        self.balance-=n;self.out[k]+=n; self.minimum=min(self.minimum,self.balance)
    def receipt(self): self.balance+=12
def replay(history):
    s=initial
    for k,y in history: s=update(s,k,y)
    return s
def paths(goal,w,m):
    def walk(s,h,bad):
        if done(s,goal):
            yield h
            return
        k=design(s,goal)[1]
        y=experiment(k,w,m)
        for error in range(2-int(bad)):
            yield from walk(update(s,k,y^error),h+[(k,y^error)],bad or error)
    y=experiment('D',w,m)
    yield from walk(update(initial,'D',1),[('D',1)],y!=1)
scope='two declared wirings; wiring and delegated attribute fixed throughout reference and service episode; <=1 erroneous recorded reference answer including archive; clean restorative service reader; stable binary choice bridge'
def pack(h):
    return json.dumps(dict(scope=scope,evidence=h,identified=live(replay(h))),separators=(',',':'))
def install(image):
    doc=json.loads(image)
    s=replay(doc['evidence'])
    assert doc['scope']==scope and [list(h) for h in live(s)]==doc['identified'] and live(s)
    return live(s)
def measure(s,w,hs,kind):
    ws={h[0] for h in hs}; ms={h[1] for h in hs}
    log=[]; vals={}
    if 1 in ms:
        vals[1]=obs(s)&1; log.append('read')
    if 0 in ms:
        if kind=='fixed':
            t=move(move(s,0,w),1,w)
            vals[0]=obs(t)&1
            end=move(move(t,0,w),1,w);log.extend(range(5))
        else:
            p=rob if kind=='robust' or len(ws)>1 else [data['program'],data['repaired_program']][next(iter(ws))]
            vals[0],end=run_tree(p,s,w,log)
        assert end==s
    return vals,len(log)
def service(triple,w,m,hs,kind):
    readings=[measure(s,w,hs,kind) for s in triple]
    agreement={k:len({v[k] for v,_ in readings})==1 for k in readings[0][0]}
    correct=len({attribute(s,m) for s in triple})==1
    return agreement,correct,sum(n for _,n in readings)
def main():
    seed=update(initial,'D',1)
    goals=['full','mandate']
    trees={g:tree(seed,g) for g in goals}
    groups={}
    archives={}
    finance={}
    trajectories=list(product(range(8),repeat=3))
    for g in goals:
        counts=Counter(); maxima=Counter()
        for w,m in worlds:
            for h in paths(g,w,m):
                image=pack(h);hs=install(image)
                assert (w,m) in hs and len({v for _,v in hs})==1
                archives[image]=1
                cost=sum(prices[k] for k,y in h)
                counts['histories_by_world']+=1
                for triple in trajectories:
                    a,correct,n=service(triple,w,m,hs,'adaptive')
                    release=all(a.values());assert release==correct
                    wallet=Wallet(110)
                    for key,price in [('setup',8),('history',cost),('policy synthesis',6),('package and copy',4),('validation and replay',4),('three assays',n),('two process steps',2),('routing',1)]:
                        wallet.pay(key,price)
                    if release: wallet.receipt()
                    else: wallet.pay('quarantine',3)
                    counts['release' if release else 'quarantine']+=1
                    maxima['max_prepaid']=max(maxima['max_prepaid'],sum(wallet.out.values()))
                    maxima['max_history_cost']=max(maxima['max_history_cost'],cost)
                    maxima['largest_image_bytes']=max(maxima['largest_image_bytes'],len(image.encode()))
                    assert wallet.minimum>=0
        groups[g]=counts;finance[g]=maxima
    # Comparator counts use one enumeration per world, not path-weighted totals.
    comp={}
    for mode in ('no inquiry','fixed known mandate','robust known mandate','direct deferred','known both','always quarantine'):
        counts=Counter()
        for w,m in worlds:
            for triple in trajectories:
                hs=worlds if mode in ('no inquiry','direct deferred','always quarantine') else (
                    [(w,m)] if mode=='known both' else [(0,m),(1,m)])
                kind='fixed' if mode.startswith('fixed') else 'adaptive'
                a,correct,n=service(triple,w,m,hs,kind)
                release=all(a.values())
                if mode=='direct deferred' and len(set(a.values()))>1:
                    # A real admissible history for this comparator; full path family checked above.
                    h=next(paths('mandate',w,m))
                    identified=install(pack(h))[0][1];release=a[identified];counts['inquiries']+=1
                if mode=='always quarantine':release=False
                counts['release']+=release;counts['lost']+=int(correct and not release)
                counts['harm']+=int(release and not correct)
                counts['worst_reads_moves']=max(counts['worst_reads_moves'],n)
        comp[mode]=counts
    # Inherited image with intact raw evidence, wrong summary. Reject before service.
    image=next(iter(archives))
    tampered=json.loads(image);tampered['identified']=[]
    try: install(json.dumps(tampered))
    except AssertionError: detected=True
    else: detected=False
    assert detected
    return dict(signature=signature,trees=trees,design_entries=design.cache_info().currsize,
                terminal_packages=[json.loads(i) for i in archives],examples=groups,finance=finance,
                comparison=comp,replay_detected=detected)
if __name__=='__main__':
    (base/'result.json').write_text(json.dumps(main(),indent=2))
