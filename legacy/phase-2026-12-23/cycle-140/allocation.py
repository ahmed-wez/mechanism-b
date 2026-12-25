"""Compare reallocating subsequent labels versus paying for early option retention."""
from handoff import execute,compact,dual,replay_worker,score,metered,generate,json,HERE,Exhausted

def quarter(s,e):return replay_worker(s,e,4)
def entire(s,e):return replay_worker(s,e,1)

def run(seed):
    src,later,jobs=generate(seed);early=generate(seed+2000)[2][:64]
    cap=43364
    out={}
    for name,fn,k in [('honor',compact,.5),('rewrite',compact,0.),('slope',dual,0.),
                      ('partial',quarter,0.),('full',entire,0.)]:
        def fire(n,limit):
            return metered(execute,(fn,src,early,later[:n],jobs,k),limit)
        low,high=0,97
        try:fire(0,cap)
        except Exhausted:out[name]=None;continue
        while low+1<high:
            mid=(low+high)//2
            try:fire(mid,cap);low=mid
            except Exhausted:high=mid
        (_,act),ops=fire(low,cap)
        out[name]=dict(labels=low,ops=ops,loss=score(act,jobs))
    return out

if __name__=='__main__':
    rows=[run(s) for s in (231000,232000,233000,234000)]
    (HERE/'allocation.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(rows)
