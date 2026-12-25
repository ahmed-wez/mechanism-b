"""Acquire a pairing recipe from calibration outcomes; deploy it for new dimensions."""
from pathlib import Path
from itertools import product
import numpy as np,json
from scipy.special import ndtr
HERE=Path(__file__).resolve().parent
def compile_pairs(x,h,program):
    key,pattern=program
    values={'signed':x*h,'raw':h,'magnitude':abs(h),'physical':x,'index':np.arange(len(x))}[key]
    order=np.argsort(values,kind='stable')
    if pattern=='adjacent':return order.reshape(-1,2)
    if pattern=='opposite':return np.stack((order[:len(x)//2],order[len(x)//2:][::-1]),axis=1)
    return np.stack((order[:len(x)//2],order[len(x)//2:]),axis=1)
def projected(x,h,pairs):
    i,j=pairs.T
    w=(h[i]*x[i]+h[j]*x[j])/2
    p=np.empty(len(h));p[i]=w*x[i];p[j]=w*x[j]
    return p
def matchings(ids):
    if not ids:yield [];return
    i,*tail=ids
    for j in tail:
        for rem in matchings([k for k in tail if k!=j]):yield [(i,j)]+rem
def train():
    rng=np.random.default_rng(459)
    params=list(product(('signed','raw','magnitude','physical','index'),('adjacent','opposite','halves')))
    loss=np.zeros(len(params))
    beta=rng.normal(size=(512,6))
    for trial in range(64):
        h=rng.normal(size=6);h/=np.linalg.norm(h);x=rng.choice([-1,1],6)
        target=beta@h
        for j,pr in enumerate(params):
            loss[j]+=np.mean((target-beta@projected(x,h,compile_pairs(x,h,pr)))**2)/64
    result=dict(protect=params[loss.argmin()],obscure=params[loss.argmax()],
                risks={str(p):v for p,v in zip(params,loss)})
    (HERE/'method.json').write_text(json.dumps(result,indent=2))
    return json.loads((HERE/'method.json').read_text())
def main():
    method=train();rng=np.random.default_rng(4591)
    print('emitted method',method['protect'],method['obscure'])
    checks=0
    for n in (4,6,8,10):
        for _ in range(20):
            h=rng.normal(size=n);x=rng.choice([-1,1],n);h/=np.linalg.norm(h)
            vals=[np.linalg.norm(projected(x,h,np.array(m)))**2 for m in matchings(list(range(n)))]
            for name,ext in [('protect',max),('obscure',min)]:
                q=projected(x,h,compile_pairs(x,h,method[name]))
                assert abs(q@q-ext(vals))<1e-10
            checks+=1
    print('new task extrema verified by direct search',checks)
    d=np.random.default_rng(501).normal(size=(6,2));d[-1]*=2
    C=d@d.T+.12*np.eye(6);out=[]
    for n in (6,24,100):
        nr=64 if n==6 else 128
        xs=np.array(list(product((-1,1),repeat=n))) if n==6 else rng.choice([-1,1],(nr,n))
        for kind in ('local','distributed'):
            h=np.eye(1,n,n-1).ravel() if kind=='local' else np.ones(n)/np.sqrt(n)
            rows=[]
            for x in xs:
                f=x@C@x if n==6 else 1.
                vals=[]
                for name in ('protect','obscure'):
                    p=projected(x,h,compile_pairs(x,h,method[name]))
                    q=(p@p)*(.8**2/6)
                    # Centered amendment, scalar physical yield variance matched across large tasks.
                    sd=np.sqrt(f+q);vals.append([p@p,np.sqrt(2/np.pi)*f/sd,np.sqrt(2/np.pi)*sd])
                rows.append(vals)
            r=dict(n=n,kind=kind,mean=np.mean(rows,axis=0).tolist(),strict=sum(int(t[0][0]>t[1][0]+1e-10) for t in rows),tasks=nr)
            print(r);out.append(r)
    (HERE/'results.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
