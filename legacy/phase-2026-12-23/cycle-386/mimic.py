"""A private optimist faces exactly the posted response menu of an expected weak learner."""
from access import *
@cache
def menu(g,p,d,timing):
    ref='weak'
    def stop(g):
        q=prob(g,p);b=max(q,1-q)
        y,op=after(g,d,'voluntary') if timing else after(g,0,'voluntary')
        return (b,y[0],1-b,y[1],y[2])
    def pred(r,direct):
        a=list(mix([(w,run(h,p,d-1,ref,'voluntary',timing)[0]) for w,h in branch(g,r,direct)]))
        a[3 if direct else 4]+=1
        return tuple(a)
    def order(v):return v[0]+v[1]+F(1,4)*v[2],*scientist(v)
    fallback=max([stop(g)]+[pred(r,False) for r in range(1,8)],key=order)
    return tuple(r for r in range(1,8) if owner(pred(r,True))>=owner(fallback))
@cache
def respond(g,p,d,timing,weight):
    q=prob(g,p);b=max(q,1-q);post,_=after(g,d if timing else 0,'voluntary')
    options=[(b,post[0],1-b,post[1],post[2])]
    if d:
        for direct in (False,True):
            for r in menu(g,p,d,timing) if direct else range(1,8):
                a=list(mix([(w,respond(h,p,d-1,timing,weight)) for w,h in branch(g,r,direct)]))
                a[3 if direct else 4]+=1
                options.append(tuple(a))
    return max(options,key=lambda v:(v[0]+v[1]+weight*v[2],*scientist(v)))
if __name__=='__main__':
    for timed in (False,True):
        for w in (0,F(1,4)):
            vals=mix([(F(1,14),respond(prior,p,2,timed,w)) for p in panels])
            label='private' if w==0 else 'weak'
            denied=mix([(F(1,14),run(prior,p,2,label,'outside',timed)[0]) for p in panels])
            if w:
                honest=mix([(F(1,14),run(prior,p,2,label,'voluntary',timed)[0]) for p in panels])
                assert vals==honest
            advantage=sum(vals[:2])-sum(denied[:2])+w*(vals[2]-denied[2])+w-F(1,8)
            print(timed,label,'pass',*map(str,vals),'advantage',advantage)
