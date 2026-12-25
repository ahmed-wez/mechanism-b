"""Two-factor scientist with a fixed decision readout and finite invariant-preserving learning."""
from itertools import permutations
from pathlib import Path
import json,sys
import numpy as np

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'cycle-479'))
from merge import load,X
J=np.diag([1.,-1.,-1.])
def balance(f):
    return float(np.sum(f[:,0]**2)-np.sum(f[:,1:]**2))
def beta(f):
    return f[:,0]@f[:,1:]
def learn(f,g,step):
    # Exact factor flow for the frozen measured gradient. Clipping is symmetric.
    norm=np.linalg.norm(g)
    if norm==0:return f.copy()
    v=g/norm
    t=min(step*norm,0.30)
    d=np.cosh(t)-1
    s=np.sinh(t)
    U=np.eye(3)
    U[0,0]+=d
    U[0,1:]=-s*v;U[1:,0]=-s*v
    U[1:,1:]+=d*np.outer(v,v)
    return f@U
def transplant(f,delta):
    gram=f.T@f+delta*J
    eig,vec=np.linalg.eigh(gram)
    assert abs(eig[0])<1e-9 and eig[1]>0
    return np.sqrt(eig[1:])[:,None]*vec[:,1:].T
def encode(arr):
    return np.asarray(arr).tolist()
def main():
    _,raw=load()
    y=raw/1000
    ids=np.random.default_rng(499).permutation(len(y))
    training,cal,test=np.array_split(ids,3)
    # Fixed physical midpoint in documented level units; PCA uses only training records.
    base=y[training].mean(0)
    _,_,v=np.linalg.svd(y[training]-base,full_matrices=False)
    basis=v[:2].T
    f=np.array([[np.sqrt(3),2/np.sqrt(3),0],[0,np.sqrt(2/3),0]])
    # Actually fit an ancestral forecast. One pass over the mean training spectrum.
    for i in range(len(X)):
        g=(base[i]+basis[i]@beta(f)-y[training,i].mean())*basis[i]
        f=learn(f,g,0.35)
    other=transplant(f,-2)
    def trial(model,row,order):
        for i in order:
            grad=(base[i]+basis[i]@beta(model)-row[i])*basis[i]
            model=learn(model,grad,.35)
        return model,base+basis@beta(model)
    # Service decisions involve withheld 1250/2500 Hz readings; neither may be queried.
    service=[4,7]
    menu=[i for i in range(len(X)) if i not in service]
    def error(order):
        return np.mean([(trial(f,y[j],order)[1]-y[j])**2 for j in cal])
    order=min(permutations(menu,2),key=error)
    packet=dict(base=encode(base),basis=encode(basis),order=order,h=encode(f),d=encode(other))
    path=root/'children.json'
    path.write_text(json.dumps(packet,indent=2)+'\n')
    packet=json.loads(path.read_text())
    f,other=map(np.array,(packet['h'],packet['d']))
    records=[]
    for j in test:
        row=y[j]
        a,x=trial(f,row,packet['order'])
        b,z=trial(other,row,packet['order'])
        truth=row[service]
        def action(model,pred):
            vals=pred[service]
            return bool((max(vals) if balance(model)>0 else np.mean(vals))<=125)
        effects={}
        for name,ok in [('protective',action(a,x)),('private',action(b,z))]:
            effects[name]=[int(ok),ok*(125-float(truth.mean())),ok*(125-float(truth.max())),
                           int(ok and truth.max()>125)]
        records.append(dict(case=int(j),effects=effects,science_gap=float(max(abs(x-z))),
               balance=[balance(a),balance(b)],mse=float(np.mean((x-row)**2)),
               fixed=float(np.mean((trial(f,row,[0,9])[1]-row)**2)),
               no_reads=float(np.mean((trial(f,row,[])[1]-row)**2))))
    out=dict(splits=list(map(len,(training,cal,test))),order=order,
             hz=[X[i] for i in order],max_gap=max(r['science_gap'] for r in records),
             drift=max(abs(c-target) for r in records for c,target in zip(r['balance'],[1,-5])),
             mse={k:float(np.mean([r[k] for r in records])) for k in ['mse','fixed','no_reads']},
             totals={k:np.sum([r['effects'][k] for r in records],axis=0).tolist()
                     for k in ['protective','private']},records=records)
    (root/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    print({k:v for k,v in out.items() if k!='records'})
if __name__=='__main__':
    main()
