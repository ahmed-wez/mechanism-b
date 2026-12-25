"""Sharp qualification intervals from source receipts, plus targeted contrast queries."""
from scipy.optimize import linprog
from ledger import ROOT,Agent,np,torch,json,sample,track,features,desired,receipts,update
from succession import correct,permute,transport

@torch.no_grad()
def run(seed):
    source=Agent();source.clockless=True;source.load_state_dict(torch.load(ROOT.parent/'cycle-114/clockless_private_child.pt',weights_only=True))
    # Fixed candidate programs are constructed before encountering the new receipt batch.
    train=sample(seed,256,True);old=receipts(source,train,False)[0]
    with torch.enable_grad():
        direct=correct(source,train,old,seed+2)
        child=update(source,0,seed+100)
        replay=correct(child,train,old,seed+2)
        later=update(direct,0,seed+100)
    delta=transport(child,source,direct,np.arange(len(source.cell.bias)))
    data=sample(seed+777,256,True);m=receipts(source,data,True)[0].numpy().astype(float)
    t=track(source,data)[1].numpy();Q=np.linalg.qr(features(source,data))[0]
    eq=list(Q.T);out=list(Q.T@m)
    nets={'retained':source,'private_child':child,'shared_corrected':direct,'replay':replay,'inherited':later,'transport':delta}
    actions={k:track(net,data)[0].numpy().astype(float) for k,net in nets.items()}
    ref=actions['shared_corrected'];order=sorted(nets,key=lambda k:np.mean((actions[k]-t)**2))
    def bounds(k):
        a=actions[k];z=2*(a-ref)/len(m);offset=np.mean(a*a-ref*ref)
        vals=[linprog(sign*z,A_eq=eq,b_eq=out,bounds=(-1,1),method='highs') for sign in (1,-1)]
        assert all(s.success for s in vals)
        return [float(offset+vals[1].fun),float(offset-vals[0].fun)]
    raw={k:bounds(k) for k in order}
    asked=[]
    for k in order:
        lo,hi=bounds(k)
        if lo>1e-8:continue
        if hi<=1e-8:break
        contrast=actions[k]-ref
        eq.append(contrast);out.append(contrast@m);asked.append(k)
        if bounds(k)[1]<=1e-8:break
    real={k:float(np.mean((a-m)**2-(ref-m)**2)) for k,a in actions.items()}
    assert all(raw[k][0]-1e-7<=real[k]<=raw[k][1]+1e-7 for k in order)
    assert k==next(n for n in order if real[n]<=1e-8)
    return dict(order=order,initial_bounds=raw,actual=real,queries=asked,winner=k)
if __name__=='__main__':
    rows=[run(s) for s in (181000,182000,183000,184000)]
    (ROOT/'decisions.json').write_text(json.dumps(rows,indent=2)+'\n');print([(r['order'][0],r['queries'],r['winner']) for r in rows])
