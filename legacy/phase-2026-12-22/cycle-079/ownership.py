"""Price access to the same catalog under independent and common outlet ownership."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations_with_replacement
import json,random,sys
from market import MENUS,FULL
from study import load
S=(1,2,3)
def run(path):
    rows=list(load(path));ids=list(range(len(rows)));random.Random(2079).shuffle(ids)
    test=Counter(tuple(i for i in rows[n][1] if i<4) for n in ids[2500:])
    n=sum(test.values());m=(1,2,3,4)
    a=sum(w*m[h[0]] for h,w in test.items() if h[0] not in S)
    b=sum(w*m[next(v for v in h if v in S)] for h,w in test.items() if h[0] not in S)
    out=[]
    for k in (2,3,4):
        for f in range(1,k+1):
            def score(portfolio):
                cash=tops=0
                for h,w in test.items():
                    for v in h:
                        owned=sum(v in menu for menu in portfolio)
                        rivals=(k-f)*(v in S)
                        if owned+rivals:
                            cash+=F(w*m[v]*owned,owned+rivals)
                            tops+=w*(v==h[0]);break
                return cash/n,F(tops,n)
            base=score((S,)*f)
            opening=score((FULL,)+(S,)*(f-1))
            assert opening[0]-base[0]==F(a,n)-F(f*b,k*n)
            candidates=list(combinations_with_replacement(MENUS,f))
            # Finite empirical best responses, reported descriptively on this sample.
            best=max((score(p),p) for p in candidates)
            best_full=max((score(p),p) for p in candidates if FULL in p)
            per_person=[(m[h[0]]-F(f,k)*m[next(v for v in h if v in S)]) if h[0] not in S else 0 for h in test]
            gain=opening[0]-base[0]
            se=(sum(w*(v-gain)**2 for w,v in zip(test.values(),per_person))/(n*(n-1)))**0.5
            out.append(dict(outlets=k,owned=f,opening_gain=gain,person_se=se,
                            strongest_cash=best, best_requiring_one_full=best_full))
    return dict(loss_weight=F(b,n),new_margin_weight=F(a,n),critical_independence_ratio=F(b,a),cases=out)
if __name__=='__main__':print(json.dumps(run(sys.argv[1]),indent=2,default=str))
