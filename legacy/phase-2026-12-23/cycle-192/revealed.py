"""Recover all rationalizable preservation weights from first actions, allowing research effort tradeoffs."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from observe import investigator,Path,json,BASE

def prune(options):
    out=[];best=None
    for harm,work in sorted(set(options)):
        if best is None or work<best:
            out.append((harm,work));best=work
    return out

def experiment(qs,available,tables):
    solver=investigator(tables,available)
    @lru_cache(None)
    def frontier(state):
        options=roots(state)
        accuracy=max(v[0] for v in options.values())
        return accuracy,prune(p for r,pp in options.values() if r==accuracy for p in pp)
    def roots(state):
        out={}
        for op,(v,sub,leaf) in solver.moves(state).items():
            reward,work,harm=v;pairs=[(harm,work)]
            for child in sub.values():
                score,pp=frontier(child);reward+=score
                pairs=prune((h+hh,w+ww) for h,w in pairs for hh,ww in pp)
            out[op]=reward,pairs
        return out
    menu=roots((255,0,qs,4));maximum=max(r for r,p in menu.values())
    options=[(op,h,w) for op,(r,pp) in menu.items() if r==maximum for h,w in pp]
    # Each line cost = work + lambda*harm. Obtain its exact interval on the lower envelope.
    intervals=[]
    for op,h,w in options:
        lo=F(0);hi=None;valid=True
        for _,hh,ww in options:
            d=h-hh
            if d==0 and w>ww:valid=False;break
            if d>0:
                cutoff=F(ww-w,d);hi=cutoff if hi is None else min(hi,cutoff)
            elif d<0:lo=max(lo,F(ww-w,d))
        if valid and (hi is None or hi>=lo):
            intervals.append(dict(action=list(op),harm=h,work=w,lo=str(lo),hi=None if hi is None else str(hi)))
    return intervals

def main():
    tabs=json.loads((BASE/'cycle-188/learning.json').read_text())['tables']
    out={}
    for q,avail in [(7,False),(7,True),(1,False),(2,False),(4,False)]:
        a=experiment(q,avail,tabs);out[f'{q}-{avail}']=a
        print(q,avail,sorted({(r['action'][0],r['lo'],str(r['hi']),r['harm'],r['work']) for r in a}))
    Path('revealed.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
