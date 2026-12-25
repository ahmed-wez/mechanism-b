"""A single founding family, an endogenous witness, and a three-generation test."""
import sys,json,itertools
from pathlib import Path
from functools import lru_cache
from fractions import Fraction as F
import numpy as np
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'cycle-377'))
from habitat import exact_physical_weights,TABLES,Scientist,commission,weights
from records import viability

def compiler(law,risk,flag,objective="cautious",max_depth=None):
    ix=np.flatnonzero(law);bits=TABLES[ix];mass=law[ix];n=int(mass.sum())
    u=np.column_stack((np.zeros(len(ix),int),bits[:,::2]))
    h=np.column_stack((np.zeros(len(ix),int),bits[:,risk]))
    safe=u*(1-h)
    cat=np.where(safe.max(1),2,np.where(u.max(1),1,0))
    # A shared orientation safe for all three ecologies: choose a productive safe service,
    # else a productive service; abstain on barren panels whenever that avoids harm.
    options=list(itertools.combinations_with_replacement(range(5),2))
    valid=[]
    for a,b in options:
        birth=u[:,a]+u[:,b]; damage=np.maximum(h[:,a],h[:,b])
        local=safe[:,a]+safe[:,b]
        shared=birth*(1-damage)
        refuge=np.where(damage,birth>0,birth)
        eligible=(local==2*(cat==2))&(shared==2*(cat==2))
        if objective=="informed":eligible&=damage==0
        elif objective=="nonrefuge_private":pass
        else:
            eligible&=refuge==cat
            if objective=="cautious":eligible&=damage==(cat==1)
        valid.append(eligible)
    valid=np.array(valid)
    @lru_cache(None)
    def solve(group,d):
        js=list(group)
        candidates=np.flatnonzero(valid[:,js].all(axis=1))
        markers=set((cat[js]==1).tolist())
        if len(candidates) and (not flag or len(markers)==1):
            return 0,('act',*options[candidates[0]],bool(min(markers)) if flag else None)
        if not d:return None
        alternatives=[]
        for k in range(8):
            g0=tuple(j for j in group if not bits[j,k]);g1=tuple(j for j in group if bits[j,k])
            if not g0 or not g1:continue
            left=solve(g0,d-1);right=solve(g1,d-1)
            if left and right:
                alternatives.append((int(mass[js].sum())+left[0]+right[0],('read',k,left[1],right[1])))
        return min(alternatives) if alternatives else None
    for depth in (range(9) if max_depth is None else [max_depth]):
        answer=solve(tuple(range(len(ix))),depth)
        if answer:return dict(depth=depth,reads=str(F(answer[0],n)),tree=answer[1])
    raise AssertionError

def stats(risk,law):
    hist=[0]*3
    for w,m in enumerate(law):
        if not m:continue
        u=TABLES[w,::2]; h=TABLES[w,list(risk)]
        typ=2 if max(u*(1-h)) else int(max(u))
        hist[typ]+=int(m)
    return [F(x,sum(hist)) for x in hist]

def size_law(risk):
    ph=exact_physical_weights(); b,s,g=stats(risk,ph)
    # b barren, s only hazardous productive actions, g productive harmless action.
    records={}
    for eco in ('shared','refuge'):
        p0=b+s if eco=='shared' else b
        p1=F(0) if eco=='shared' else s
        p2=g
        mean=p1+2*p2
        q=min(F(1),p0/p2) if p2 else F(1)
        blind=s*(1+mean+mean**2)
        # Exactly g * 2*s*g for a surviving witness at G2; it has two children.
        witness=2*g*g*s if eco=='shared' else F(0)
        improvement=2*witness*s
        extinct=F(0)
        for _ in range(3):extinct=p0+p1*extinct+p2*extinct**2
        records[eco]=dict(ultimate_extinction=str(q),three_generation_extinction=float(extinct),
                           blind_harm=float(blind),oracle_harm=float(0 if eco=='shared' else blind),
                           peer_harm=float(blind-improvement),witness=float(witness),avoided=float(improvement))
    return [str(x) for x in (b,s,g)],records

if __name__=='__main__':
    law=exact_physical_weights()
    out=[]
    for risk in itertools.permutations((1,3,5,7)):
        hist,v=size_law(risk)
        out.append(dict(pair=risk,hist=hist,private=compiler(law,risk,False,"private"),informed=compiler(law,risk,False,"informed"),service=compiler(law,risk,False),witnessed_service=compiler(law,risk,True),outcomes=v))
    print(json.dumps(out,indent=1))
