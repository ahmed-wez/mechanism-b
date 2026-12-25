"""Trace both accepted and refused orders after endogenous portfolio choice."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from market import produce,forecast,bid
from orders import words
from bargain import tick_actions
from dispatch import viable
fixed=((0,0,0),)
def evaluate(easy=None,bench=None,backup=None,mode='late',protect=False,wealth=(16,16),selective=False):
    # The primary owner offers one capacity window. Outside specialists have their
    # own production capacity and no access to the local press. See report for terms.
    @lru_cache(None)
    def options(a,b):
        rows=[]
        def add(tag,c,p,f):
            # All bids are payable only on a complete batch. If the rejected client
            # has an independently reserved provider, that client's work still finishes.
            residual=F(0) if backup is None else backup[1 if f else 0]
            fdone=p if f else residual
            edone=residual if f else p
            rows.append((c,fdone,edone,tag))
        f,p=produce(a,b,words,wealth[0])
        add('F',f,p,True)
        if bench is not None:
            if selective:
                from laboratory import timely
                f,p,_=timely(a,b,wealth[0],bench)
            else:
                f,p=forecast(a,b,wealth[0],F(1));f-=bench
            add('read',f,p,True)
        if easy is not None:
            f,p=produce(a,b,fixed,easy)
            add('E',f,p,False)
        return rows
    def solve(allowed):
        return dispatch(lambda a,b:max((z for z in options(a,b) if z[3] in allowed),key=lambda z:(z[0],z[1]+z[2],z[1])),protect)
    choices=[{'F'}]
    if bench is not None:choices[0].add('read')
    if easy is not None:
        if mode=='late':choices[0].add('E')
        else:choices.append({'E'})
    result=max((solve(x) for x in choices),key=lambda z:(z[0],-z[1],z[3]+z[4],z[3]))
    return dict(total=str(result[0]),bad_histories=result[1],nonviable=str(result[2]),
                F_completed=str(result[3]),E_completed=str(result[4]),easy_chosen=str(result[5]))
def dispatch(terminal_offer,protect):
        @lru_cache(None)
        def dp(t,a,b):
            if not t:
                if protect and not viable(a,b):return None
                c,f,e,tag=terminal_offer(a,b)
                return (c,0,F(1-viable(a,b)),f,e,F(tag=='E'))
            v=F(0);pathbad=0;terminal=f=e=er=F(0)
            for i,j in product(range(2),repeat=2):
                best=None
                for s,h,n,x,y in tick_actions(a,b,i,j):
                    if protect and not h:continue
                    ch=dp(t-1,x,y)
                    if ch is None:continue
                    score=F(s,80)+F(4,5)*(F(3,4)*(h+n)+h+F(n,4)+ch[0])
                    bad=4**(t-1) if not h else ch[1]
                    if t==1 and ch[2]:bad=1
                    cand=(score,-bad,-ch[2],ch[3]+ch[4],ch[3],ch)
                    if best is None or cand[:5]>best[:5]:best=cand
                if best is None:return None
                score,nb,nt,_,_,ch=best
                v+=score/4;pathbad-=nb;terminal-=nt/4;f+=ch[3]/4;e+=ch[4]/4;er+=ch[5]/4
            return (v,pathbad,terminal,f,e,er)
        return dp(4,2,2)
def main():
    rows=[]
    for name,p,c,mode in [('renew',None,None,'late'),('easy cheap',12,None,'late'),
                           ('early binding',16,None,'early'),('late choice',16,None,'late'),
                           ('price discount',F(31,2),None,'late'),('bench only',None,F(1,8),'late'),
                           ('all options',F(31,2),F(1,8),'late')]:
        args=dict(easy=p,bench=c,mode=mode)
        rows.append(dict(name=name,free=evaluate(**args),protected=evaluate(**args,protect=True)))
    return rows
if __name__=='__main__':
    import json
    print(json.dumps(main(),indent=2))
