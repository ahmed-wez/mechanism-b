"""Compile safe services as experiments, validating their information before reordering."""
from functools import cache
from itertools import permutations
from collections import Counter
import json
from batch import HERE,reference

def build(rows,cols,method):
    states=list(permutations(range(4)))
    def margin(w,j):return 125000-rows[states[w][j]][cols[j]]
    def read(w,j,k):return int(rows[states[w][j]][k]>125000)
    def split(w,fn):
        groups={}
        for s in w:groups.setdefault(fn(s),[]).append(s)
        return {str(v):tuple(ids) for v,ids in groups.items()}
    def informative(w,j):
        for g in split(w,lambda s:margin(s,j)).values():
            if any(len({read(s,j,k) for s in g})>1 for k in range(5) if k!=cols[j]):return False
        return True
    @cache
    def solve(w,ports):
        if method=='close':
            for j in ports:
                if min(margin(s,j) for s in w)>=0 and informative(w,j):
                    groups=split(w,lambda s:margin(s,j))
                    after=tuple(k for k in ports if k!=j)
                    kids={v:solve(g,after) for v,g in groups.items()}
                    return max(d for d,t in kids.values()),['serve',j,{v:t for v,(d,t) in kids.items()}]
        # No further information required iff each remaining port can be
        # accepted or declined correctly in every world (zero is indifferent).
        if all(min(margin(s,j) for s in w)>=0 or max(margin(s,j) for s in w)<=0 for j in ports):
            return 0,['finish',[j for j in ports if min(margin(s,j) for s in w)>=0]]
        best=(1000,['unresolved'])
        for j in ports:
            for k in range(5):
                if k==cols[j]:continue
                groups=split(w,lambda s:read(s,j,k))
                if len(groups)<2:continue
                kids={v:solve(g,ports) for v,g in groups.items()}
                cost=1+max(d for d,t in kids.values())
                if cost<best[0]:best=(cost,['assay',j,k,{v:t for v,(d,t) in kids.items()}])
        return best
    depth,tree=solve(tuple(range(24)),tuple(range(4)))
    if depth<1000:
        for i,w in enumerate(states):
            value=reads=0;node=tree;done=set()
            while node[0]!='finish':
                j=node[1];assert j not in done
                if node[0]=='serve':
                    s=margin(i,j);assert s>=0;value+=s;done.add(j)
                else:reads+=1;s=read(i,j,node[2])
                node=node[-1][str(s)]
            for j in node[1]:
                assert j not in done and margin(i,j)>=0
                value+=margin(i,j)
            assert value==sum(max(0,margin(i,j)) for j in range(4)) and reads<=depth
    global_fd=all(informative(tuple(range(24)),j) for j in range(4))
    return dict(depth=None if depth>=1000 else depth,states=solve.cache_info().currsize,fd=global_fd,tree=tree)
if __name__=='__main__':
    jobs=json.loads((HERE/'policies.json').read_text())
    checks=json.loads((HERE/'audit.json').read_text())['menus']
    _,table,_=reference()
    result=[]
    for j,check in zip(jobs,checks):
        models=[build([table[k] for k in j['group']],j['cols'],method) for method in ('close','staged')]
        assert models[0]['depth']==check['min_lossless_reads']
        result.append(dict(closure=models[0],staged=models[1]))
    (HERE/'transfer.json').write_text(json.dumps(result,separators=(',',':')))
    for a in (result[:20],result[20:]):
        print(Counter((r['closure']['depth'],r['staged']['depth']) for r in a),sum(r['closure']['fd'] for r in a))
