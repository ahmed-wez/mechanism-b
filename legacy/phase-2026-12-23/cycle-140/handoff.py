"""Two-stage parties must serve the same first cohort before seeing the later charter."""
from budget import HERE,D,generate,metered,Exhausted,score,json,statistics

def prediction(w,x):
    a,b,c,d,e,f=x
    return w[0]+w[1]*b+w[2]*c+w[3]*d+w[4]*e+w[5]*f

def step(w,x,y):
    a,b,c,d,e,f=x
    delta=.19*(y-prediction(w,x))
    w[0]+=delta;w[1]+=delta*b;w[2]+=delta*c;w[3]+=delta*d;w[4]+=delta*e;w[5]+=delta*f

def actions(w,rows):
    return [prediction(w,x) for x,_,_ in rows]

def adapt(w,rows,k):
    for x,p,h in rows:step(w,x,p+k*(h-p))
    return w

def compact(source,early):
    w=adapt([0.]*D,source,.5)
    k,late,jobs=yield actions(w,early)
    return actions(adapt(w,late,k),jobs)

def dual(source,early):
    w=[0.]*D;slope=[0.]*D
    for x,p,h in source:
        step(w,x,(p+h)*.5);step(slope,x,h-p)
    k,late,jobs=yield actions(w,early)
    w=[a+(k-.5)*b for a,b in zip(w,slope)]
    return actions(adapt(w,late,k),jobs)

def replay_worker(source,early,stride):
    w=[0.]*D;stored=[]
    for i,row in enumerate(source):
        x,p,h=row
        step(w,x,p+.5*(h-p))
        if i%stride==0:stored.append(row)
    k,late,jobs=yield actions(w,early)
    if k!=.5:
        if stride==1:w=adapt([0.]*D,stored,k)
        else:w=adapt(w,stored,k)
    return actions(adapt(w,late,k),jobs)

def coresets(source,early):
    # Keep extremes of each measured input coordinate, then spend labels on redesign.
    w=[0.]*D;high=[None]*5;low=[None]*5
    for row in source:
        x,p,h=row
        step(w,x,p+.5*(h-p))
        for i in range(5):
            if high[i] is None or x[i+1]>high[i][0][i+1]:high[i]=row
            if low[i] is None or x[i+1]<low[i][0][i+1]:low[i]=row
    k,late,jobs=yield actions(w,early)
    if k!=.5:w=adapt(w,high+low,k)
    return actions(adapt(w,late,k),jobs)

def execute(fn,src,early,late,jobs,k):
    g=fn(iter(src),early)
    first=next(g)
    try:g.send((k,late,jobs))
    except StopIteration as done:return first,done.value
    raise AssertionError('extra handoff')

def run(seed):
    source,later,jobs=generate(seed)
    early=generate(seed+2000)[2][:64]
    methods={'shared':compact,'delegate':compact,'dual':dual,'replay':lambda s,e:replay_worker(s,e,1),
             'quarter':lambda s,e:replay_worker(s,e,4),'extremes':coresets}
    out=[]
    for n in (0,8,96):
        for k in (0.,.5,1.):
            results={};ref=None
            for name,fn in methods.items():
                args=fn,source,early,later[:n],jobs,k
                (first,last),ops=metered(execute,args,10**6)
                if ref is None:ref=first
                assert max(abs(a-b) for a,b in zip(ref,first))<1e-12
                if name=='shared':cap=ops
                fits=[]
                for ratio in (1.,1.25,1.5,2.):
                    try:metered(execute,args,int(cap*ratio));fits.append(True)
                    except Exhausted:fits.append(False)
                if seed!=230000:assert fits==[ops<=int(cap*r) for r in (1.,1.25,1.5,2.)],(seed,n,k,name,ops,cap,fits)
                results[name]=dict(ops=ops,fits=fits,loss=score(last,jobs))
                if name=='dual':reference=last
                if name=='replay':assert max(abs(a-b) for a,b in zip(last,reference))<1e-12
            out.append(dict(n=n,k=k,methods=results))
    return out
if __name__=='__main__':
    run(230000)
    rows=[run(s) for s in (231000,232000,233000,234000)]
    (HERE/'handoff.json').write_text(json.dumps(rows,indent=2)+'\n')
    for i in (0,3,6):
        r=rows[0][i]
        print(r['n'],[(k,v['ops'],round(statistics.mean(run[i]['methods'][k]['loss'][0] for run in rows),5)) for k,v in r['methods'].items()])
