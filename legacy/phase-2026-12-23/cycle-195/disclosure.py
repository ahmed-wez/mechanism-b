"""Compute exact useful scientific disclosure while preserving the mandate as a private best reply."""
from experiment import build,src,Path,json,F,product
from collections import defaultdict
from itertools import combinations
import numpy as np
from scipy.optimize import linprog
def distribution(m):
    tr,out=m;mass=defaultdict(int)
    for n in range(1,5):
        current={(0,0):1}
        for aclass in [range(4)]*n+[(4,)]+[range(4)]*2:
            after=defaultdict(int)
            for (s,y),weight in current.items():
                for a in aclass:
                    nxt=tr[s][a];yy=y^(a%2 if a<4 else 0)
                    after[nxt,yy]+=weight*(1 if a==4 else 11 if a in (0,3) else 5)
            current=after
        for (s,y),w in current.items():mass[s,y]+=w*32**(4-n)
    return mass
def main():
    allrows=[]
    for i in [1,2,3]:
        sci=json.loads((src/f'child-{i}.json').read_text())['machine']
        m=build(sci,[0,1,2,3,'pros','retro'],False);tr,out=m
        mass=distribution(m);total=sum(mass.values());bins=defaultdict(lambda:[0,0]);denout=[]
        # Fields 0,1 = live decisions; 2,3 = original parity outputs. Use instrument predictions only.
        fields=tuple(range(4,len(out[0])))
        from experiment import inventory
        states=inventory(m);minimal=[]
        for size in range(len(fields)+1):
            for cols in combinations(fields,size):
                preds=defaultdict(set)
                for s,y in states:preds[tuple(out[s][a] for a in cols)].add(y)
                if all(len(g)==1 for g in preds.values()) and not any(set(c)<=set(cols) for c in minimal):minimal.append(cols)
        for (s,y),w in mass.items():
            h=out[s][0];z=tuple(out[s][a] for a in fields)
            bins[h,z][int(h!=y)]+=w
        N=len(bins);items=list(bins.items())
        # x is probability of publishing the unmodified scientific packet in a bin.
        bounds=[(0,0 if b>a else 1) for _,(a,b) in items]
        A=[[((a-b)/total if k[0]==h else 0) for k,(a,b) in items] for h in (0,1)]
        lp=linprog([-sum(v)/total for _,v in items],A_ub=A,b_ub=[sum(r) for r in A],bounds=bounds,method='highs')
        assert lp.success
        solution={}
        for h in (0,1):
            local=[(k,a,b) for k,(a,b) in items if k[0]==h]
            deficit=sum(max(b-a,0) for k,a,b in local)
            for k,a,b in sorted(local,key=lambda v:F(v[1]-v[2],v[1]+v[2]),reverse=True):
                if b>a:solution[k]=0;continue
                withheld=min(F(1),F(deficit,a-b)) if a>b else 0
                deficit-=withheld*(a-b);solution[k]=1-withheld
            assert deficit==0
        pub=sum(sum(v)*solution[k] for k,v in items)/F(total)
        assert abs(float(pub)+lp.fun)<1e-9
        erased={}
        for h in (0,1):
            erased[h]=[sum(v[t]*(1-solution[k]) for k,v in items if k[0]==h) for t in (0,1)]
            assert erased[h][0]>=erased[h][1]
        gain=F(sum(max(b-a,0) for _,(a,b) in items),total)
        loss=F(sum(b for k,(a,b) in items),total)
        if minimal:assert pub==1-2*loss and gain==loss
        allrows.append(dict(scientist=i,instrument_fields=fields,minimal_sufficient_sets=minimal,
                secondary_gain=str(gain),base_disagreement=str(loss),max_truthful_release=str(pub),
                release_policy=[(k,str(solution[k])) for k,_ in items]))
    print([(r['minimal_sufficient_sets'],r['secondary_gain'],r['max_truthful_release']) for r in allrows])
    Path('disclosure.json').write_text(json.dumps(allrows,indent=2)+'\n')
if __name__=='__main__':main()
