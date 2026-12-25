"""Identify implemented weights from an authenticated teaching step with known batch."""
from objectives import HERE,json,np,Agent,torch,correct,receipts,sample,track,strata,K

def test(row):
    seed=row['seed']
    root=Agent();root.clockless=True
    root.load_state_dict(torch.load(HERE.parent/'cycle-114/clockless_private_child.pt',weights_only=True))
    data=sample(seed,256,True)
    old=correct(root,data,receipts(root,data,False)[0],seed+2)
    z=sample(seed+1100,96,True);idx=strata(z)
    u,p,*_=track(old,z);loss=(u-z[5]).square()
    def grad(value):
        return np.concatenate([v.detach().double().numpy().ravel() for v in torch.autograd.grad(value,tuple(old.parameters()),retain_graph=True)])
    private=grad((u-p).square().mean())
    G=np.column_stack([grad(K*(loss*(idx==k)).mean()) for k in range(K)])
    rows=[]
    for w in row['weights']:
        actual=grad(((u-p).square()+K*torch.tensor(w,dtype=u.dtype)[idx]*loss).mean())
        recovered=np.linalg.lstsq(G,actual-private,rcond=None)[0]
        rows.append(float(np.max(abs(recovered-w))))
    return dict(rank=int(np.linalg.matrix_rank(G)),condition=float(np.linalg.cond(G)),errors=rows)
if __name__=='__main__':
    out=[test(r) for r in json.loads((HERE/'results.json').read_text())]
    (HERE/'gradients.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
