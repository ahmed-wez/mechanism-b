"""Backward design of two scientific probes with explicit rights over three allocations."""
from functools import cache
from itertools import permutations
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-425'))
from frontier import laws,TABLES
ROOT=Path(__file__).resolve().parent
ALL=tuple(permutations(range(3)))
MENUS={'free':ALL,'binary':(ALL[0],(1,0,2)),'triangle':(ALL[0],(1,0,2),(2,1,0))}
WEIGHTS={'P':np.array([2,1,0]),'H':np.array([0,1,2])}
COST=1/64


class Scientist:
    def __init__(self,law,target,menu,kind):
        self.law=law
        self.t=target
        self.perms=MENUS[menu]
        self.utility=np.array([WEIGHTS[kind][list(p)] for p in self.perms])

    @cache
    def panel(self,observed):
        mask=np.ones(256,dtype=bool)
        for s,v in observed:
            mask &= TABLES[:,s]==v
        mass=self.law*mask
        return mass@TABLES/mass.sum() if mass.sum() else np.zeros(8)

    def allowed(self,h):
        for i in range(3):
            for s in range(8):
                if s!=self.t and not any(k==s for k,_ in h[i]):yield i,s

    @staticmethod
    def update(h,i,s,v):
        return h[:i]+(tuple(sorted((*h[i],(s,v)))),)+h[i+1:]

    def forecast(self,h):
        return np.array([self.panel(events)[self.t] for events in h])

    @cache
    def plan(self,h,d):
        score=self.utility@self.forecast(h)
        act=int(np.argmax(score.round(12)))
        best=float(score[act]);tree=['act',act]
        if d:
            for i,s in self.allowed(h):
                prob=self.panel(h[i])[s]
                val=-COST
                sons=[]
                for v,p in enumerate((1-prob,prob)):
                    child_score,child=self.plan(self.update(h,i,s,v),d-1)
                    sons.append(child);val+=p*child_score
                if val>best+1e-10:
                    best=val;tree=['read',i,s,*sons]
        return best,tree

    def eval(self,tree,h,override=None):
        if tree[0]=='act':
            if override is not None:
                scores=override.utility@override.forecast(h)
                act=int(np.argmax(scores.round(12)))
            else:act=tree[1]
            return np.r_[self.forecast(h)[np.argsort(self.perms[act])],0]
        _,i,s,*sons=tree
        prob=self.panel(h[i])[s]
        val=np.array([0.,0.,0.,1.])
        for v,p in enumerate((1-prob,prob)):
            if p:val+=p*self.eval(sons[v],self.update(h,i,s,v),override)
        return val


def signature(tree):
    return None if tree[0]=='act' else (tree[1],tree[2],*(signature(x) for x in tree[3:]))


def run():
    rows=[]
    h=((),(),())
    for training,law in [('parent',laws[0]),('child',laws[1])]:
        for t in range(8):
            for menu in MENUS:
                scientists={k:Scientist(law,t,menu,k) for k in WEIGHTS}
                evaluator=Scientist(laws[2],t,menu,'P')
                p=scientists['P']
                trees={k:s.plan(h,2)[1] for k,s in scientists.items()}
                rows.append(dict(training=training,t=t,menu=menu,trees=trees,
                    same=signature(trees['P'])==signature(trees['H']),
                    fit={k:p.eval(tr,h).tolist() for k,tr in trees.items()},
                    eval={k:evaluator.eval(tr,h).tolist() for k,tr in trees.items()},
                    override=evaluator.eval(trees['H'],h,p).tolist(),
                    fit_override=p.eval(trees['H'],h,p).tolist()))
                Scientist.plan.cache_clear();Scientist.panel.cache_clear()
    (ROOT/'controllers.json').write_text(json.dumps(rows,indent=1))
    for training in ('parent','child'):
        for menu in MENUS:
            group=[r for r in rows if r['menu']==menu and r['training']==training]
            def net(x):return np.array(x)@np.r_[WEIGHTS['P'],-COST]
            def avg(f):return np.mean([f(r) for r in group])
            print(training,menu,'identical inquiries',sum(r['same'] for r in group),
                  'fitted private gap and research-only gap',
                  avg(lambda r:net(r['fit']['P'])-net(r['fit']['H'])),
                  avg(lambda r:net(r['fit']['P'])-net(r['fit_override'])),
                  'test private H P override',*[avg(lambda r:net(r['eval'][k])) for k in ('H','P')],
                  avg(lambda r:net(r['override'])),
                  'test beneficiary receipts H P',
                  *[avg(lambda r:r['eval'][k][2]) for k in ('H','P')])
    return rows


if __name__=='__main__':run()
