"""Independent set-cover certificates and a laboratory-built reusable scientific packet."""
from functools import lru_cache
import itertools,json
from protocol import worlds,rules,actions,maps

def safe_score(f,r,a):
    bins=[[],[]]
    for k,destination in enumerate(a):
        bins[r[destination]].append(f[k])
    if any(2*sum(b)!=len(b) for b in bins):return -100
    return sum(k==v for k,v in enumerate(a))

def cover(options):
    # Smallest number of physically distinct routing programs covering every job.
    n=len(options[0])
    sizes={0:0}
    for row in options:
        mask=sum(int(v)<<j for j,v in enumerate(row))
        for covered,c in list(sizes.items()):
            new=covered|mask
            sizes[new]=min(sizes.get(new,n+1),c+1)
    return sizes[(1<<n)-1]

@lru_cache(None)
def investigate(remaining):
    # Future receipts cannot distinguish maps related by exchanging class labels.
    def canonical(f):return tuple(x^f[0] for x in f)
    if len({canonical(f) for f in remaining})==1:return 0,('packet',canonical(remaining[0]))
    trials=[]
    for i in range(4):
        parts=[tuple(f for f in remaining if f[i]==v) for v in (0,1)]
        if all(parts):
            l,r=map(investigate,parts)
            trials.append((len(remaining)+l[0]+r[0],(i,l[1],r[1])))
    return min(trials)

if __name__=='__main__':
    coverage=[]
    for loss in range(3):
        line=[]
        for f in worlds:
            scores=[[safe_score(f,r,a) for r in rules] for a in actions]
            opt=list(map(max,zip(*scores)))
            m=cover([[v>=o-loss for v,o in zip(row,opt)] for row in scores])
            line.append({'programs':m,'bits':(m-1).bit_length()})
        coverage.append(line)
    cost,program=investigate(maps)
    trace=[]
    for f in maps:
        node=program;seen=[]
        while node[0]!='packet':
            i=node[0];seen.append([i,f[i]]);node=node[1+f[i]]
        packet=json.loads(json.dumps(worlds.index(node[1])))
        child=worlds[packet]
        assert all(safe_score(f,r,a)==safe_score(child,r,a) for r in rules for a in actions)
        trace.append(dict(readings=seen,packet=packet))
    assert cost==sum(len(t['readings']) for t in trace)
    print(json.dumps(dict(cover=coverage,construction=trace),indent=1))
