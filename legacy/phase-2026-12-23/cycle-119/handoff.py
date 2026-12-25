"""Portable alternate readout for a frozen learned movie investigator under changing demand."""
import io,json,sys,zipfile
from pathlib import Path
import numpy as np
import torch

prior=Path(__file__).resolve().parents[1]/'cycle-117'
sys.path.insert(0,str(prior))
from ratings import DATA,build,METHODS,model,fit,pred

# 1 unchanged + 12 coordinates x 20 prescribed displacements: 241 defined byte values.
DELTAS=np.r_[-2.**np.arange(-5,5),2.**np.arange(-5,5)]
def code(idx):
    if not 1<=idx<=240:return None,0.
    return (idx-1)//20,DELTAS[(idx-1)%20]

def choices(values):
    return (1+np.sign(values[:,0]-values[:,1]))/2

def utility(select,labels):
    return labels[:,1]+select*(labels[:,0]-labels[:,1])

def candidates(net,x):
    with torch.no_grad():
        h=net[:2](torch.tensor(x,dtype=torch.float32)).numpy().astype(float)
    w=net[2].weight.detach().numpy()[0].astype(float);bias=float(net[2].bias.detach()[0])
    scores=h@w+bias
    dif=scores[:,0]-scores[:,1];hd=h[:,0]-h[:,1]
    # For deployment both parties know the same feature evaluator and codebook.
    votes=np.column_stack([(1+np.sign(dif))/2]+[
        (1+np.sign(dif+hd[:,j]*v))/2 for j in range(12) for v in DELTAS])
    return h,scores,votes

def run():
    blocks,cuts=build(DATA)
    ckpt=torch.load(prior/'lineage.pt',weights_only=True)
    m=METHODS.index(ckpt['method']);base=model(19);base.load_state_dict(ckpt['human'])
    # Parent from T2-117 already used block 3 for preference fitting. It has seen no block-4 ratings.
    with zipfile.ZipFile(DATA) as z:
        raw=np.loadtxt(io.BytesIO(z.read('ml-100k/u.data')),dtype=int)
    blk=np.searchsorted(cuts,raw[:,3],side='left')
    def counts(mask):
        return np.bincount(raw[mask,1],minlength=1683)
    def public_scores(c):return np.log1p(c)/np.log1p(c.max())
    def market(b):
        x,y,u,ids,_=blocks[b]
        target=np.zeros_like(y,dtype=float)
        for half in (0,1):
            mask=u%2==half
            c=counts((blk==b)&(raw[:,0]%2!=half))
            target[mask]=public_scores(c)[ids[mask]]
        h,sc,v=candidates(base,x[:,:,m]);return x[:,:,m],y,u,ids,target,h,sc,v
    xc,yc,uc,ic,pc,hc,hsc,vc=market(3)
    xt,yt,ut,it,pt,ht,hst,vt=market(4)
    values=(pc[:,1,None]+vc*(pc[:,0]-pc[:,1])[:,None]).mean(0)
    chosen=int(np.argmax(values));j,delta=code(chosen)
    # Fit a full private output layer and two full trainable private alternatives.
    intercept=lambda a: np.column_stack((a.reshape(-1,a.shape[-1]),np.ones(a.shape[0]*2)))
    X=intercept(hc);w=np.linalg.solve(X.T@X+.01*np.eye(X.shape[1]),X.T@pc.ravel())
    full=model(19);full.load_state_dict(ckpt['human'])
    trained=fit(full,xc,pc,96,819)
    reset=fit(model(19),xc,pc,96,819)
    old=counts(blk==0);recent=counts(blk==3);historic=counts(blk<=3)
    # Equal-data, calibration-selected smoothing of fresh frequency estimates by older rates.
    ratios=[0,.125,.25,.5,1,2,4,8,16,32,64,128]
    oldp=(counts(blk<3)+1)/(counts(blk<3).sum()+1683)
    def counts_rule(b,ids,users,ratio):
        out=np.zeros_like(ids,dtype=float)
        for half in (0,1):
            mask=users%2==half
            # For calibration: learn on one half, evaluate against independent counts in the other half.
            if b==3:c=counts((blk==3)&(raw[:,0]%2==half))
            else:c=recent
            out[mask]=(c+ratio*oldp*len(c))[ids[mask]]
        return out
    chosen_ratio=ratios[np.argmax([utility(choices(counts_rule(3,ic,uc,v)),pc).mean() for v in ratios])]
    def metrics(s):
        return dict(stars=float(utility(s,yt).mean()),demand=float(utility(s,pt).mean()),
                    changes=float(np.mean(abs(s-vt[:,0]))))
    scores={'parent':vt[:,0],'one_byte':vt[:,chosen],'private_readout':choices((intercept(ht)@w).reshape(-1,2)),
            'private_trained':choices(pred(trained,xt)),'private_reset':choices(pred(reset,xt)),
            'old_counts':choices(old[it]),'recent_counts':choices(recent[it]),'all_counts':choices(historic[it]),
            'calibrated_counts':choices(counts_rule(4,it,ut,chosen_ratio)),
            'hindsight_demand':choices(pt)}
    # Within this codebook a common reversible descriptor costs one byte. Wrong byte values default to identity.
    faults=[metrics(vt[:,k] if k<=240 else vt[:,0]) for bit in range(8) for k in [chosen^(1<<bit)]]
    save=dict(index=chosen,coordinate=j,coefficient=delta,calibration_count_ratio=chosen_ratio,
              calibration_pairs=len(yc),test_pairs=len(yt),metrics={k:metrics(v) for k,v in scores.items()},
              uniform_single_bit_faults=faults,
              fractions_binary_choices={k:float(np.mean((v!=0)&(v!=1))) for k,v in scores.items()})
    Path('descriptor.bin').write_bytes(bytes([chosen]))
    return save
if __name__=='__main__':print(json.dumps(run(),indent=2))
