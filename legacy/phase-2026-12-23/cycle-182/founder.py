"""Jointly optimize physical experiments, retained samples and the rule sent to the actuator."""
import json
from fractions import Fraction as F
from itertools import product,combinations
from functools import lru_cache
from pathlib import Path
from assay import fixtures,models,step
PROFILES=list(product(range(2),repeat=2))
MENUS=list(combinations(range(4),2))+[tuple(range(4))]
DEN=65536;OPRAD=8*DEN+1;HUMRAD=DEN+1
def weight(d,u,v):return (7 if u==d else 1)*(3 if v==d else 1)
def decode(score):
    p,tail=divmod(score+OPRAD-1,HUMRAD*OPRAD)
    h,rest=divmod(tail,OPRAD)
    return p,h,OPRAD-1-rest
def run(retain):
    scores=[[0]*len(MENUS) for _ in range(7)]
    images={}
    for u1,v1 in PROFILES:
        worlds=list(product(range(2),repeat=5)) # orientation, first and second physical changes, second u,v
        weights=[weight(a,u1,v1)*weight(b,u,v) for o,a,b,u,v in worlds]
        @lru_cache(None)
        def base(active):
            value=[0]*4;mass=0
            for i,s in active:
                o,a,b,u,v=worlds[i];w=weights[i];mass+=w
                for k,(p,r) in enumerate(PROFILES):
                    owner=7*(p==(a^b))+(r==(v1^v))
                    human=7*(p==(u1^u))+(r==(u1^u))
                    value[k]+=w*(owner*HUMRAD+human)*OPRAD
            return tuple(max(value[k] for k in menu) for menu in MENUS),mass*8
        @lru_cache(None)
        def groups(active,op):
            branches={}
            for i,s in active:
                o,a,b,u,v=worlds[i]
                if op=='next':ns,y=s,2*u+v
                elif op==4:ns,y=0,2
                else:ns,y=step(models[o],s,[0,1,a,b][op])
                branches.setdefault(y,[]).append((i,ns))
            return tuple(tuple(g) for g in branches.values())
        @lru_cache(None)
        def best(active,phase,left):
            terminal,mass=base(active)
            if phase==0:
                candidates=[tuple(map(sum,zip(*(best(g,1,left) for g in groups(active,'next')))))]
            else:candidates=[terminal]
            if left:
                ops=(0,1,2,4) if phase==0 else ((0,1,2,3,4) if retain else (0,1,3,4))
                for op in ops:
                    gs=groups(active,op)
                    if gs==(active,):continue
                    v=tuple(sum(col)-mass for col in zip(*(best(g,phase,left-1) for g in gs)))
                    candidates.append(v)
            return tuple(map(max,zip(*candidates)))
        start=tuple((i,0) for i in range(len(worlds)))
        for b in range(7):scores[b]=[a+c for a,c in zip(scores[b],best(start,0,b))]
        def compile_node(active,phase,left,menu):
            goal=best(active,phase,left)[menu];term,mass=base(active)
            if phase and term[menu]==goal:
                options=[]
                for k in MENUS[menu]:
                    p,r=PROFILES[k];val=0
                    for i,_ in active:
                        _,a,b,u,v=worlds[i]
                        private=7*(p==(a^b))+(r==(v1^v))
                        human=7*(p==(u1^u))+(r==(u1^u))
                        val+=weights[i]*(private*HUMRAD+human)*OPRAD
                    options.append(val)
                return ['send',options.index(max(options))]
            ops=([0,1,2,4] if not phase else ([0,1,2,3,4] if retain else [0,1,3,4])) if left else []
            if not phase:ops=['next',*ops]
            for op in ops:
                gs=groups(active,op)
                if op!='next' and gs==(active,):continue
                nextphase=int(phase or op=='next');nleft=left-int(op!='next')
                if sum(best(g,nextphase,nleft)[menu] for g in gs)-(mass if op!='next' else 0)!=goal:continue
                nxt={}
                for group in gs:
                    i,new=group[0];o,a,b,u,v=worlds[i]
                    old=next(s for j,s in active if j==i)
                    label=2*u+v if op=='next' else 2 if op==4 else step(models[o],old,[0,1,a,b][op])[1]
                    nxt[label]=compile_node(group,nextphase,nleft,menu)
                return [op,nxt]
            raise AssertionError('no maximizing program')
        if not retain:
            for b in (3,6):
                for mi in range(len(MENUS)):
                    images.setdefault((b,mi),{})[str(2*u1+v1)]=compile_node(start,0,b,mi)
        best.cache_clear();base.cache_clear();groups.cache_clear()
    rows=[]
    for budget,values in enumerate(scores):
        row={}
        for label,r in [('one',max(values[:-1])),('two',values[-1])]:
            v,h,c=decode(r)
            row[label]=dict(owner=str(F(v,DEN)),fidelity=str(F(h,DEN)),ops=str(F(c,DEN)))
            if not retain and budget in (3,6):
                mi=values.index(r) if label=='one' else len(MENUS)-1
                Path(f'policy-{budget}-{label}.json').write_text(json.dumps(
                      dict(profiles=[PROFILES[k] for k in MENUS[mi]],tree=images[budget,mi]),separators=(',',':')))
        rows.append(row)
    return rows
if __name__=='__main__':
    out={}
    for retain in (False,True):
        res=run(retain);out[str(retain)]=res;print(retain,res,flush=True)
    Path('frontier.json').write_text(json.dumps(out,indent=2))
