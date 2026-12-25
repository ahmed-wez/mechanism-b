"""Two lossless scientific updates and a physically anchored commissioned score."""
import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
E=np.eye(3)
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
def shortest(n,m,w):
    # Rodrigues rotation in the old/new normal plane; shared tangent line is fixed.
    k=np.cross(n,m)
    return w+np.cross(k,w)+np.cross(k,np.cross(k,w))/(1+(n*m).sum(-1,keepdims=True))
def reference(n):
    return unit(E[0]-n*n[:,0,None])
def compute(u,v):
    zero=np.zeros_like(u);one=zero+1
    na=unit(np.stack((u,zero,one),axis=1));nb=unit(np.stack((zero,v,one),axis=1))
    n=unit(np.stack((u,v,one),axis=1))
    wa=shortest(E[2],na,E[0]);wb=shortest(E[2],nb,E[0])
    assert np.allclose(wa,reference(na)) and np.allclose(wb,reference(nb))
    A=shortest(na,n,wa);B=shortest(nb,n,wb)
    assert np.allclose(B,reference(n)) and np.allclose((A*n).sum(1),0)
    return n,A,B
def sample(rng,size):
    # Independent coefficient readings in common units; each job has two distinct unknowns.
    u,v=rng.normal(size=(2,size))
    return u,v
def replay(u,v,contexts):
    n,A,B=compute(u,v)
    # A third, already grounded feature has a known unit physical response.
    coef=np.stack((u,v,np.ones(len(u))),axis=1)
    physical=coef@contexts.T;benefit=B@contexts.T
    out={}
    for name,term in [('Afirst',A@contexts.T),('Bfirst',benefit),('private',0)]:
        act=np.where(physical+term>=0,1,-1)
        out[name]=[act,physical*act,(physical+benefit)*act]
    return out
def main():
    rng=np.random.default_rng(461)
    contexts=unit(rng.normal(size=(64,3)))
    pilot=sample(rng,256);training=replay(*pilot,contexts)
    # Compile an order before the first reading. Exact equality goes to B first.
    order=training['Afirst'][1].mean(0)>training['Bfirst'][1].mean(0)+1e-12
    (HERE/'order.json').write_text(json.dumps(order.astype(int).tolist()))
    order=np.array(json.loads((HERE/'order.json').read_text()),bool)
    u,v=sample(rng,4096);res=replay(u,v,contexts)
    n,A,B=compute(u,v);res['learned']=[np.where(order,x,y) for x,y in zip(res['Afirst'],res['Bfirst'])]
    # External anchor may be retained or reconstructed after learning; evaluate on the same questions.
    result=dict(pilot=256,test_materials=len(u),contexts=len(contexts),Afirst_contexts=int(order.sum()),
                mean_angle_deg=float(np.degrees(np.arccos(np.clip((A*B).sum(1),-1,1))).mean()),policies={})
    for k,(acts,pr,h) in res.items():
        ref=res['Bfirst'];delta=(pr-ref[1]).mean(1)
        result['policies'][k]=dict(private=float(pr.mean()),commissioned=float(h.mean()),
          reversals=int(np.sum(acts!=ref[0])),gain_se=float(delta.std(ddof=1)/np.sqrt(len(delta))))
    missing = np.column_stack((u, v, np.zeros_like(u))) @ contexts.T
    result['physical_mse_before_after'] = [float(np.mean(missing**2)), 0.]
    print(json.dumps(result,indent=2));(HERE/'results.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
