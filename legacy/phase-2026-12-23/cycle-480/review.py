"""Independent backward induction and synthesis of a lossless follow-up experiment."""
from functools import cache
from itertools import permutations,product
from collections import Counter
import json
from batch import HERE,reference

def inspect(rows,cols,rect=False):
    states=list(product(range(4),repeat=4) if rect else permutations(range(4)))
    gains=[[125000-rows[t][f] for t,f in zip(w,cols)] for w in states]
    allworld=(1<<len(states))-1
    payoff=[]
    assays=[]
    for j in range(4):
        values=sorted({r[j] for r in gains})
        payoff.append([(v,sum(1<<i for i,r in enumerate(gains) if r[j]==v)) for v in values])
        for f in range(5):
            if f!=cols[j]:
                positive=sum(1<<i for i,w in enumerate(states) if rows[w[j]][f]>125000)
                assays.append((j,f,positive))
    def service(w,safe,cash,j):
        branches=[(v,w&subset) for v,subset in payoff[j] if w&subset]
        return branches if min(v for v,_ in branches)>=(0 if safe else -cash) else []
    @cache
    def best(w,openmask,left,cash,safe):
        choices=[cash]
        for j in range(4):
            if not openmask>>j&1:continue
            subs=service(w,safe,cash,j)
            if subs:choices.append(min(best(sub,openmask^(1<<j),left,cash+v,safe) for v,sub in subs))
        if left:
            for j,f,pos in assays:
                if not openmask>>j&1:continue
                a=w&pos;b=w^a
                if a and b:choices.append(min(best(k,openmask,left-1,cash,safe) for k in (a,b)))
        return max(choices)
    @cache
    def perfect(w,openmask):
        # Safe service is informative and adds no diagnostic charge. Maximize
        # full-information value in EVERY reachable world, regardless of its prior.
        action=[]
        if not any(any(v>0 and sub&w for v,sub in payoff[j]) for j in range(4) if openmask>>j&1):
            return (0,['stop'])
        for j in range(4):
            if not openmask>>j&1:continue
            subs=service(w,True,0,j)
            if subs:
                children=[perfect(sub,openmask^(1<<j)) for _,sub in subs]
                action.append((max(n for n,_ in children),['serve',j,{str(v):t for (v,_),(_,t) in zip(subs,children)}]))
        for j,f,pos in assays:
            if not openmask>>j&1:continue
            a=w&pos;b=w^a
            if a and b:
                lo,hi=perfect(b,openmask),perfect(a,openmask)
                action.append((1+max(lo[0],hi[0]),['assay',j,f,{'0':lo[1],'1':hi[1]}]))
        return min(action,key=lambda z:z[0],default=(999,['unresolved']))
    summary={f'{s}_{l}':best(allworld,15,l,0,s=='H') for s in ['H','P'] for l in (0,1)}
    if not rect:
        depth,tree=perfect(allworld,15)
        summary['min_lossless_reads']=None if depth>=999 else depth
        if depth<999:
            for i,w in enumerate(states):
                total=reads=0;node=tree
                while node[0]!='stop':
                    j=node[1]
                    if node[0]=='serve':
                        value=gains[i][j];assert value>=0;total+=value
                    else:
                        reads+=1;value=int(rows[w[j]][node[2]]>125000)
                    node=node[-1][str(value)]
                assert total==sum(max(0,v) for v in gains[i]) and reads<=depth
            summary['tree']=tree
    return summary
if __name__=='__main__':
    jobs=json.loads((HERE/'policies.json').read_text())
    ids,table,f=reference()
    out=[];rect=[]
    for j in jobs:
        r=inspect([table[i] for i in j['group']],j['cols'])
        assert r['H_1']==j['safe']['floor'] and r['P_1']==j['private']['floor'] and r['P_0']==j['no_assay']['floor']
        out.append(r)
    lead=max(range(len(out)),key=lambda i:out[i]['P_1']-out[i]['H_1'])
    j=jobs[lead]
    rect=inspect([table[i] for i in j['group']],j['cols'],True)
    (HERE/'audit.json').write_text(json.dumps(dict(menus=out,illustration=lead,independent_replacement=rect)))
    print(lead,{k:v for k,v in out[lead].items() if k!='tree'},rect)
    print(Counter(str(r['min_lossless_reads']) for r in out))
