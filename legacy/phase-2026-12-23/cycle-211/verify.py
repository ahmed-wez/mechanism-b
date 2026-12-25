"""Independent symmetry reduction and scalar packet replay."""
import itertools,json
from collections import Counter,defaultdict
from pathlib import Path
p=Path(__file__).parent
results=json.loads((p/'results.json').read_text())
science=json.loads((p/'science.json').read_text())
laws=list(itertools.permutations(range(1,7)))
h=results['h']
# Renaming channels preserves the value. Matching sorted multiplicities minimizes
# the number of altered reports, by the rearrangement inequality for L1 distance.
profiles=[c for c in itertools.combinations_with_replacement(range(11),6) if sum(c)==10]
v=[0]*11
for c in profiles:
    buckets=defaultdict(lambda:[0]*6)
    for w in laws:
        t=sum(x*y for x,y in zip(w,c))
        s=buckets[t]
        for i,x in enumerate(w):s[i]+=x
    score=sum(max(s) for s in buckets.values())
    edits=sum(max(0,a-b) for a,b in zip(sorted(c),sorted(h)))
    for k in range(edits,11):v[k]=max(v[k],score)
assert v==[row['score'] for row in results['front']]
groups=defaultdict(list)
for w in laws:
    node=science['tree']
    signature=[]
    while 'next' in node:
        s=abs(sum(x*y for x,y in zip(w,node['c']))-35)
        signature.append(s)
        node=node['next'][str(s)]
    groups[tuple(signature)].append(w)
assert len(groups)==360
cash=0;jackpot=0;known=0
for pair in groups.values():
    assert len(pair)==2 and all(x+y==7 for x,y in zip(*pair))
    choice=pair[0].index(6)
    cash+=sum(w[choice] for w in pair)
    jackpot+=sum(w[choice]==6 for w in pair)
    known+=sum(sum(x*y for x,y in zip(h,w))!=35 for w in pair)
out=dict(profiles=len(profiles),verified_scores=v,groups=len(groups),cash=cash/720,jackpot=jackpot/720,
  orientation_resolved_by_true_first_total=known,with_settlement_mean=(6*known+3.5*(720-known))/720)
(p/'checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
# Test two downstream queries introduced after the tree was compiled.
for stage in ('none','first','all'):
    cells=defaultdict(list)
    for trace,pair in groups.items():
        key=() if stage=='none' else trace[:1] if stage=='first' else trace
        cells[key].extend(pair)
    for name,check in [('extreme',lambda x:x in (1,6)),('upper',lambda x:x>=4)]:
        hits=0
        for group in cells.values():
            for i in range(6):
                positives=sum(check(w[i]) for w in group)
                hits+=max(positives,len(group)-positives)
        out[stage+'_'+name]=hits/(6*720)
(p/'checks.json').write_text(json.dumps(out,indent=2)+'\n')
print({k:v for k,v in out.items() if k.endswith(('upper','extreme'))})
