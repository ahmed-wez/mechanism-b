"""Does one safe policy dominate every implementable private plan, state by state?"""
from functools import cache
from itertools import permutations
from collections import Counter
import json
from batch import HERE,reference

def gate(rows,cols,budget):
    worlds=list(permutations(range(4)))
    gains=[[125000-rows[t][c] for t,c in zip(w,cols)] for w in worlds]
    root=(tuple(range(24)),tuple(range(4)),budget,0)
    @cache
    def options(w,ports,b,cash,safe):
        opts=[]
        for j in ports:
            vals={gains[i][j] for i in w}
            if min(vals)>=(0 if safe else -cash):
                opts.append([ (tuple(i for i in w if gains[i][j]==v),tuple(k for k in ports if k!=j),b,cash+v) for v in vals])
            if b:
                for c in range(5):
                    if c==cols[j]:continue
                    yes=tuple(i for i in w if rows[worlds[i][j]][c]>125000)
                    if 0<len(yes)<len(w):
                        opts.append([(yes,ports,b-1,cash),(tuple(i for i in w if i not in yes),ports,b-1,cash)])
        return opts
    @cache
    def individual(w,ports,b,cash):
        best={i:cash for i in w}
        for branches in options(w,ports,b,cash,False):
            for branch in branches:
                for i,v in individual(*branch).items():best[i]=max(best[i],v)
        return best
    target=individual(*root)
    @cache
    def covers(w,ports,b,cash):
        if all(cash>=target[i] for i in w):return True
        return any(all(covers(*branch) for branch in branches) for branches in options(w,ports,b,cash,True))
    return dict(dominates=covers(*root),private_envelope_is_oracle=all(target[i]==sum(max(0,g) for g in gains[i]) for i in target))
if __name__=='__main__':
    jobs=json.loads((HERE/'policies.json').read_text())
    _,table,_=reference()
    out=[]
    for i,j in enumerate(jobs):
        out.append([gate([table[s] for s in j['group']],j['cols'],b) for b in range(4 if i==36 else 2)])
    (HERE/'founder-gate.json').write_text(json.dumps(out))
    print(Counter((r[0]['dominates'],r[1]['dominates']) for r in out),out[36])
