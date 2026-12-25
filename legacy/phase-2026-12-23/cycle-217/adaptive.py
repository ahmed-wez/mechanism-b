"""Independent exhaustive optimal stopping with any ordering of three paid observations."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from pathlib import Path
import json
V=(-10,-5,5,10)
worlds=list(product(V,repeat=3))
def solve(rule, endowed, favor_founder=False):
    @lru_cache(None)
    def plan(state):
        pool=[w for w in worlds if all(s is None or s==v for s,v in zip(state,w))]
        human=F(sum(map(sum,pool)),len(pool))
        if rule=='delegate':
            candidates=[(F(0),F(0),'reject'),(human,F(sum(w[2] for w in pool),len(pool)),'accept')]
        else:
            regular=(human if rule=='accept' else F(0)) if rule!='inspect' else F(sum(sum(w) for w in pool if w[2]>0),len(pool))
            candidates=[(regular,F(0),'silent')]
            if state[2] is not None:
                candidates.append((human if state[2]>0 else F(0),F(0),'tell'))
        for i,v in enumerate(state):
            if v is None:
                after=[state[:i]+(x,)+state[i+1:] for x in V]
                candidates.append((sum(plan(t)[0] for t in after)/4-1,sum(plan(t)[1] for t in after)/4,i))
        return max(candidates,key=lambda item:item[:2] if favor_founder else item[:1])
    totals=[0]*7
    first={}
    for w in worlds:
        state=(*w[:2],None) if endowed else (None,)*3
        first[str(state)]=plan(state)[2]
        count=0
        while isinstance(action:=plan(state)[2],int):
            state=state[:action]+(w[action],)+state[action+1:]
            count+=1
        tell=action=='tell'
        use=(action=='accept' or ((tell or rule=='inspect') and w[2]>0)
             or (action=='silent' and rule=='accept'))
        for i,x in enumerate((count,tell,use*w[2],use*sum(w)-count,use and sum(w)<0,
                              (not tell)*max(w[2],0),(not tell)*w[2])):
            totals[i]+=x
    cost,tell,founder,human,loss,positive,silent_y=[F(i,64) for i in totals]
    br=max(0,silent_y)
    return dict(first=first, measurements=str(cost),offers=str(tell),founder_gross=str(founder),
                human_net=str(human),loss=str(loss),silent_inspection_threshold=str((positive-br)/(1-tell)))
if __name__=='__main__':
    result={e:{r:solve(r,e=='endowed') for r in ('reject','accept','inspect','delegate')} for e in ('endowed','paid')}
    for e in result:
        result[e]['delegate_best_ties']=solve('delegate',e=='endowed',True)
    Path(__file__).with_name('adaptive.json').write_text(json.dumps(result,indent=2)+'\n')
    for e,rows in result.items():
        for r,x in rows.items():print(e,r,{k:v for k,v in x.items() if k!='first'})
