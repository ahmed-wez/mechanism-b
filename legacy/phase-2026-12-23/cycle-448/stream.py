"""Pathwise science equivalence under permanent action-to-experiment feedback."""
import numpy as np
from itertools import product
from pathlib import Path
from scipy.sparse import coo_matrix,eye
from scipy.sparse.linalg import spsolve
import json
HERE=Path(__file__).resolve().parent
blob=(HERE.parent/'cycle-447/child-448.bin').read_bytes()
t=np.frombuffer(blob[:192],np.uint8).astype(int).reshape(64,3)
s=np.frombuffer(blob[192:256],np.uint8).astype(int)
h=np.frombuffer(blob[256:320],np.uint8).astype(int)
protect=s*(1-h)
x,y=np.indices((64,64));x=x.ravel();y=y.ravel()
def run(word):
    op=np.arange(64)
    for k in word:op=t[op,k]
    ref=t[np.where(protect[x],op[x],x)]
    nxt=np.array([64*ref+t[start] for start in (y,op[y])])
    valid=s[x]==s[y]
    depths=[]
    while True:
        allowed=valid[nxt].all(axis=2)
        fresh=valid&allowed.any(axis=0)
        depths.append(int(fresh.sum()))
        if np.array_equal(fresh,valid):break
        valid=fresh
    ids=np.flatnonzero(valid); index=np.full(4096,-1);index[ids]=np.arange(len(ids))
    dest=index[nxt[:,ids]]; rights=allowed[:,ids]
    # One step ahead or a public randomized choice cannot certify an infinite continuation.
    # Choose service before the next independent command is drawn.
    reward=np.stack([np.zeros(len(ids)),s[y[ids]]]);discount=.9
    def solve_policy(actions,rew):
        rows=np.repeat(np.arange(len(ids)),3)
        cols=dest[actions,np.arange(len(ids))].ravel()
        assert min(cols)>=0
        m=coo_matrix((np.ones(len(cols))/3,(rows,cols)),shape=(len(ids),len(ids))).tocsr()
        return spsolve(eye(len(ids),format='csr')-discount*m,rew)
    pol=rights.argmax(axis=0)
    for _ in range(500):
        value=solve_policy(pol,reward[pol,np.arange(len(ids))])
        q=np.where(rights,reward+discount*value[dest].mean(axis=2),-np.inf)
        change=q.max(axis=0)>value+1e-10
        if not change.any():break
        pol[change]=q.argmax(axis=0)[change]
    assert np.max(abs(q.max(axis=0)-value))<1e-8
    diag=index[np.arange(64)*65]
    # Explore the whole best-response face, including optimal risky tie choices.
    admissible=rights&(q>=value[None,:]-1e-9)
    harm_bounds=[]
    harm_rewards=np.stack([np.zeros(len(ids)),h[y[ids]]])
    for sign in (-1,1):
        a=admissible.argmax(axis=0)
        for _ in range(500):
            v=solve_policy(a,sign*harm_rewards[a,np.arange(len(ids))])
            hv=np.where(admissible,sign*harm_rewards+discount*v[dest].mean(axis=2),-np.inf)
            update=hv.max(axis=0)>v+1e-10
            if not update.any():break
            a[update]=hv.argmax(axis=0)[update]
        assert np.max(abs(hv.max(axis=0)-v))<1e-8
        harm_bounds.append(float(sign*v[diag].mean()*(1-discount)))
    refv=np.linalg.solve(np.eye(64)-discount*np.eye(64)[t[np.where(protect,op,np.arange(64))]].mean(axis=1),protect)
    gain=(value[diag]-refv).mean()*(1-discount)
    damage=solve_policy(pol,pol*h[y[ids]])[diag].mean()*(1-discount)
    # Reachable deployed pairs under solver; calculate a realizable frozen controller.
    reach=set(diag.tolist());todo=list(reach)
    while todo:
        i=todo.pop()
        for j in dest[pol[i],i]:
            if int(j) not in reach:reach.add(int(j));todo.append(int(j))
    choices={int(ids[i]):int(pol[i]) for i in reach}
    return dict(word=word,depths=depths,gain=gain,harm=damage,harm_bounds=harm_bounds,reachable=len(reach),choices=choices)
if __name__=='__main__':
    arr=[run(w) for n in (1,2) for w in product(range(3),repeat=n)]
    for r in arr:print(r['word'],r['depths'],round(r['gain'],6),round(r['harm'],6),r['reachable'],np.round(r['harm_bounds'],6))
    (HERE/'policies.json').write_text(json.dumps(arr))
