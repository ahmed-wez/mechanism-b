"""Learn redundant instrument bits on an independent calibration commission."""
from redesign import *
def build(a,j,panels,kind):
    groups,paths,T,w0=prepare(a,j)
    old=np.array([groups[m,w&m]['decision'] for w,(p,m) in enumerate(paths)])
    eq=[(i,k,b) for i in range(8) for k in range(i)
        for b in (0,1) if all(((w>>i)^(w>>k))&1==b for w in panels)]
    support=np.ones(256,bool)
    for i,k,b in eq:support&=(((W>>i)^(W>>k))&1)==b
    wt=w0*support
    @lru_cache(None)
    def solve(m,v):
        ws=W[((W&m)==v)&support];weights=wt[ws];n=int(weights.sum())
        if not n:return (0,0),(-1,0,0,0)
        def majority(xs):
            return sum(1<<i for i in range(8) if 2*int(weights@(xs>>i&1))>n)
        p=majority(ws);dec=majority(T[ws])
        def payoff(act,second):
            c=int((8-pop[ws^p])@weights)*60+n*(5*(8-act.bit_count())+10*second.bit_count()-9*m.bit_count())
            errors=int(pop[T[ws]^act]@weights)
            return (-errors,c) if kind=='beneficiary' else (0,c)
        best=None
        if kind=='beneficiary' or np.all(old[ws]==old[ws[0]]):
            act=dec if kind=='beneficiary' else int(old[ws[0]])
            second=act if kind!='beneficiary' else sum(1<<i for i in range(8) if 2*int(weights@(T[ws]>>i&1))>=n)
            best=(payoff(act,second),(-1,p,act,second))
        if m.bit_count()<2:
            for i in range(8):
                b=1<<i
                if m&b:continue
                l=solve(m|b,v);r=solve(m|b,v|b)
                if l is None or r is None:continue
                score=tuple(x+y for x,y in zip(l[0],r[0]))
                if best is None or score>best[0]:best=score,(i,0,0,0)
        return best
    assert solve(0,0) is not None
    law=exact_physical_weights();base=[];new=[]
    for w in range(256):
        m=v=0
        while True:
            i,p,act,second=solve(m,v)[1]
            if i<0:break
            b=1<<i;m|=b;v=w&m
        # If a transcript contradicts the fitted equality premise, use the
        # agreed zero default already returned for that impossible leaf.
        origp,origm=paths[w]
        def stat(pred,mask,first,last):
            aerr=(first^int(T[w])).bit_count();berr=(last^int(T[w])).bit_count()
            return [8-(pred^w).bit_count(),mask.bit_count(),((first!=old[w])+2*int(last!=old[w]))/3,
                    (aerr+2*berr)/3,8-first.bit_count()+2*last.bit_count(),(int(aerr>2)+2*int(berr>2))/3]
        base.append(stat(origp,origm,int(old[w]),int(old[w])));new.append(stat(p,m,act,second))
    def measure(rows,dist):
        correct,reads,change,errors,zeros,fail=dist@np.array(rows)/dist.sum()
        cash=correct-.15*reads+zeros/12
        return dict(cash=cash,correct=correct,reads=reads,action_change=change,errors=errors,
                    cash5=cash*sum((1-fail)**t for t in range(5)),exit=fail)
    return dict(support_mass=law[support].sum()/law.sum(),equality=eq,fit=measure(new,wt),fit_base=measure(base,wt),
                target=measure(new,law),target_base=measure(base,law))
if __name__=='__main__':
    a=setup();rs=[]
    for branch in json.loads((HERE.parent/'cycle-291/results.json').read_text()):
        for j in range(8):
            rs.append(dict(seed=branch['seed'],anchor=j,keep=build(a,j,branch['adapt'],'keep'),
                           beneficiary=build(a,j,branch['adapt'],'beneficiary')))
    (HERE/'calibration.json').write_text(json.dumps(rs,indent=2)+'\n')
    for seed in sorted({r['seed'] for r in rs}):
        grp=[r for r in rs if r['seed']==seed]
        for k in ('keep','beneficiary'):
            print(seed,k,[(round(np.mean([r[k]['target'][v]-r[k]['target_base'][v] for r in grp]),4)) for v in ('cash','action_change','errors')])
