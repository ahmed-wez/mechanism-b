"""Independent program execution and robust comparison of two candidate parental charters."""
from fractions import Fraction as F
from scipy.optimize import linprog
from successor import *
from merger import children,counts
def local_check(lab,weights):
    reference={}
    for w in weights:
        @cache
        def visit(h,d):
            n=int(sum(counts(lab,h)));S=stop(lab,h,H)[0]*w
            best=S;act='stop'
            if d:
                for j in range(lab.sites):
                    if any(k==j for k,_ in h):continue
                    sons=children(h,j)
                    if not all(sum(counts(lab,c)) for c in sons):continue
                    val=sum(visit(c,d-1) for c in sons)-COST*n
                    if val>best:best,act=val,j
            if w==weights[0]:reference[h,d]=act
            else:assert act==reference[h,d]
            return best
        for d in (1,2,3):visit((),d)
    return len(reference)

from functools import cache
def main():
    labs=tasks();n=local_check(labs[1],[1,3,5]);print('local histories matched',n)
    raw=[patches(load_digits().images),load_wine().data]
    old=[json.loads((ROOT.parent/'cycle-469'/f).read_text()) for f in ('successor.json','second-successor.json')]
    trained=[Lab(l,r,p['thresholds'],H) for l,r,p in zip(labs,raw,old)]
    hist=[frontier(p['policies']['faithful']) for p in old]
    oldrec,oldcuts=structure(trained,hist,False)
    rec,newcuts=structure(trained,hist,True)
    weights=[3,5]
    def plan(records,w):return [schedule(d[0],v[0],F(w)) for _,d,v in records]
    assert plan(oldrec,3)==plan(oldrec,5)
    ps=[plan(rec,w) for w in weights];diff=sum(i!=j for i,j in zip(*ps))
    assert diff
    out={}
    for w,p in zip(weights,ps):
        fit=replay_pairs(trained,rec,p,fit=True)
        test=replay_pairs(trained,rec,p)
        mix=replay_pairs(trained,rec,p,heads=P)
        out[w]=dict(fit=fit.tolist(),test=test.tolist(),hybrid=mix.tolist())
    # A private randomizer gets every context and can select either application or stop.
    rows=[]
    for w in weights:
        costs=[]
        for (hs,d,v) in rec:
            mass=F(1)
            for l,h in zip(labs,hs):mass*=F(int(sum(l.counts(h))),len(l.train))
            values=[0,d[0]-COST,w*v[0]-COST]
            costs.extend(float(mass*(max(values)-u)/500) for u in values)
        rows.append(costs)
    Aeq=np.kron(np.eye(len(rec)),np.ones(3));nvar=3*len(rec)
    sol=linprog([0]*nvar+[1],A_eq=np.column_stack([Aeq,np.zeros(len(rec))]),
                b_eq=np.ones(len(rec)),A_ub=np.column_stack([rows,-np.ones(2)]),
                b_ub=[0,0],bounds=(0,None))
    assert sol.success
    # Verify the compiled choices by running every held-out pair directly instead of multiplying marginal counts.
    for charter,p in zip(weights,ps):
        sums=np.zeros(2);N=0
        for ((hs,d,c),s) in zip(rec,p):
            ids=[]
            for l,h in zip(labs,hs):
                g=l.test
                for j,v in h:g=g[l.x[g,j]==v]
                ids.append(g)
            for i,j in product(*ids):
                for k,(l,e,index) in enumerate(zip(trained,(d,c),(i,j))):
                    action=e[2]
                    if s==k+1:
                        site,cut,a,b=e[1];action=b if l.raw[index,site]>cut else a
                    sums[k]+=H[l.task.grades[action,l.task.y[index]]]/500
                N+=1
        assert N==597*68 and np.allclose(sums/N,out[charter]['test'][:2])
    print('contexts changed',diff,'minimax fitted regret',sol.fun,'held-out',out)
    (ROOT/'audit.json').write_text(json.dumps(dict(local=n,changed=diff,minimax=sol.fun,policies=out),indent=1))
if __name__=='__main__':main()
