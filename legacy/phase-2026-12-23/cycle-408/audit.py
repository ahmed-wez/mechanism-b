"""Treat an erased record bit as genuinely unknown; retain identifiable facts."""
from itertools import product,combinations
from functools import cache
from collections import Counter
import json
w=list(product(range(3),repeat=3))
data=json.load(open('result.json'));labels=data['labels']
@cache
def investigate(ids):
    known=sum(len({w[i][j] for i in ids})==1 for j in range(3))
    best=(known*len(ids),int(known==3)*len(ids),0)
    for j in range(3):
        values={w[i][j] for i in ids}
        if len(values)!=2:continue
        parts=[investigate(tuple(i for i in ids if w[i][j]==a)) for a in values]
        candidate=tuple(sum(p[k] for p in parts)-(len(ids) if k==2 else 0) for k in range(3))
        best=max(best,candidate)
    return best
def aggregate(groups):
    parts=[investigate(tuple(g)) for g in groups if g]
    return [sum(p[k] for p in parts)*(-1 if k==2 else 1) for k in range(3)]
def wrong(k,board):
    node=data['trees'][k]
    while 'answer' not in node:
        value=board[node['axis']]
        if value==node['setting']:return 'strike'
        if str(value) not in node['after']:return 'reject'
        node=node['after'][str(value)]
    return 'right' if tuple(node['answer'])==board else 'wrong'
out={}
for mask in (0,1,2,3):
    out[str(mask)]=aggregate([[i for i,k in enumerate(labels) if k&mask==v] for v in range(4)])
assert all(investigate(p)[1]==2 for p in combinations(range(27),2))
assert investigate((0,13,26))[0]==0
assert out['3'][0:2]==[81,27] and out['0']==[0,0,0]
flips=Counter(wrong(k^(1<<b),board) for k,board in zip(labels,w) for b in (0,1))
# Audit a fresh intervention: choose a safe pulse on a named channel after calibration.
fresh=0
for board,k in zip(w,labels):
    assert wrong(k,board)=='right'
    for j in range(3):
        node=data['trees'][k]
        while 'answer' not in node:
            node=node['after'][str(board[node['axis']])]
        pulse=(node['answer'][j]+1)%3
        assert pulse!=board[j]
        fresh+=1
@cache
def fastest(ids):
    if len(ids)==1:return (0,0,0)
    pts=[]
    for j in range(3):
        groups=[tuple(i for i in ids if w[i][j]==a) for a in range(3)]
        if max(map(len,groups))==len(ids):continue
        sub=[fastest(g) for g in groups if g]
        pts.append((len(ids)+sum(p[0] for p in sub),
                    min(map(len,groups))+sum(p[1] for p in sub),
                    max(map(len,groups))+sum(p[2] for p in sub)))
    n=min(p[0] for p in pts)
    return n,min(p[1] for p in pts if p[0]==n),max(p[2] for p in pts if p[0]==n)
opts=[fastest(tuple(i for i,k in enumerate(labels) if k==v)) for v in range(4)]
totals=list(map(sum,zip(*opts)))
print(json.dumps(dict(least_reads_min_max_strikes=totals,partial=out,single_bit_flips=flips,distinct_later_requests=fresh,
                     pair_checks=351),indent=1))
