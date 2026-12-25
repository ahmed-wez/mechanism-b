"""Independent matrix reconstruction of what later observations erase or preserve."""
import numpy as np
from budget import generate,HERE,json
def run(s):
    early,late,test=generate(s)
    def fit(rows,w):
        b=np.zeros(6)
        for x,p,h in rows:
            x=np.array(x);b+=.19*(p+w*(h-p)-x@b)*x
        return b
    delta=fit(early,.5)-fit(early,0.)
    testx=np.array([x for x,_,_ in test])
    out={}
    for setting in ('full','restricted'):
        A=np.eye(6);b=delta.copy()
        for x,_,_ in late:
            x=np.array(x)
            if setting=='restricted':x[[3,5]]=0.
            A=(np.eye(6)-.19*np.outer(x,x))@A
            b-=.19*(x@b)*x
        assert np.allclose(A@delta,b,atol=1e-12)
        if setting=='restricted':assert np.array_equal(b[[3,5]],delta[[3,5]])
        out[setting]=dict(initial=float(np.mean((testx@delta)**2)),remaining=float(np.mean((testx@b)**2)),
                          operator_norm=float(np.linalg.norm(A,2)))
    return out
if __name__=='__main__':
    rows=[run(s) for s in (231000,232000,233000,234000)]
    (HERE/'sensitivity.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(rows)
