"""One-pass scientific workers. Count executed CPython opcodes within each worker."""
import sys,random,json,math,statistics
from pathlib import Path
HERE=Path(__file__).resolve().parent
D=6
class Exhausted(Exception):pass

def metered(function,args,cap):
    used=0
    def trace(frame,event,arg):
        nonlocal used
        if event=='call':
            frame.f_trace_opcodes=True
            frame.f_trace_lines=False
        elif event=='opcode':
            if used==cap:raise Exhausted
            used+=1
        return trace
    sys.settrace(trace)
    try:
        return function(*args),used
    finally:
        sys.settrace(None)

def generate(seed):
    rng=random.Random(seed)
    def examples(n,shift=False):
        rows=[]
        for _ in range(n):
            x,y,z=[rng.uniform(-1,1) for _ in range(3)]
            features=(1.,x,y,z,x*y,y*z)
            # Revealed outcomes of finite restoration and productive measurement.
            p=.3*x+.55*y*z+.12*z
            h=.22*x+.64*x*y-.28*z
            if shift:p+=.25*y
            rows.append((features,p+rng.gauss(0,.025),h+rng.gauss(0,.025)))
        return rows
    return examples(96),examples(96,True),examples(256,True)

def dot(w,x):
    total=0.
    for k in range(D):total+=w[k]*x[k]
    return total

def learn(w,x,label,rate):
    step=rate*(label-dot(w,x))
    for k in range(D):w[k]+=step*x[k]

def batch(w,rows,weight):
    for x,p,h in rows:learn(w,x,p+weight*(h-p),.19)

def serve(w,rows):
    actions=[]
    for x,_,_ in rows:actions.append(dot(w,x))
    return actions

def worker(source,later,jobs,weight):
    w=[0.]*D
    batch(w,source,weight)
    batch(w,later,weight)
    return serve(w,jobs)

def two_heads(source,later,jobs,weight):
    p=[0.]*D;h=[0.]*D
    for rows in (source,later):
        for x,a,b in rows:
            learn(p,x,a,.19)
            learn(h,x,b,.19)
    return serve([p[i]+weight*(h[i]-p[i]) for i in range(D)],jobs)

def rewind(source,later,jobs,weight):
    # Source is available for exactly one pass on the input interface. Explicit buffer.
    rows=[]
    for row in source:rows.append(row)
    old=[0.]*D
    batch(old,rows,.5)
    if weight!=.5:
        old=[0.]*D
        batch(old,rows,weight)
    batch(old,later,weight)
    return serve(old,jobs)

def frozen(source,later,jobs,weight):
    w=[0.]*D
    batch(w,source,.5)
    batch(w,later,weight)
    return serve(w,jobs)

def pivot(source,later,jobs,weight):
    # Store a base predictor and its derivative in objective weight.
    base=[0.]*D;slope=[0.]*D
    for x,p,h in source:
        learn(base,x,p,.19)
        learn(slope,x,h-p,.19)
    w=[base[k]+weight*slope[k] for k in range(D)]
    batch(w,later,weight)
    return serve(w,jobs)

def held(root,archive,later,jobs,weight):
    # Retained checkpoint is represented by a shared read-only reference.
    if weight==.5:return worker(archive,later,jobs,.5)
    return frozen(archive,later,jobs,weight)

def score(actions,rows):
    return [sum((v-row[k])**2 for v,row in zip(actions,rows))/len(rows) for k in (1,2)]

def run(seed):
    src,late,jobs=generate(seed);rows=[]
    # Late decisions are evaluated immediately, then after 8 and 96 further labels.
    for count in (0,8,96):
        for weight in (0.,.5,1.):
            args=(iter(src),late[:count],jobs,weight)
            ref,base=metered(worker,args,10**7)
            modes={}
            for name,fn in [('early_known',worker),('external_compiled',worker),('two_heads',two_heads),
                            ('late_pivot',pivot),('replay',rewind),('late_frozen',frozen),('retained',held)]:
                a=(iter(src),late[:count],jobs,weight)
                if fn is held:a=((0.,)*D,)+a
                out,ops=metered(fn,a,10**7)
                if name in ('external_compiled','early_known','late_pivot','two_heads','replay'):
                    assert max(abs(x-y) for x,y in zip(out,ref))<1e-12
                try:
                    metered(fn,((a[0],iter(src))+a[2:]) if fn is held else (iter(src),)+a[1:],base)
                    fits=True
                except Exhausted:fits=False
                assert fits==(ops<=base)
                modes[name]=dict(ops=ops,fits=fits,loss=score(out,jobs),delta=max(abs(x-y) for x,y in zip(out,ref)))
            rows.append(dict(count=count,weight=weight,cap=base,modes=modes))
    return rows

if __name__=='__main__':
    run(230000)  # Exclude interpreter specialization on the first invocation.
    out=[run(s) for s in (231000,232000,233000,234000)]
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    for row in out[0]:
        print(row['count'],row['weight'],row['cap'],[(k,v['ops'],round(v['delta'],3)) for k,v in row['modes'].items()])
