"""Active calibration with anonymous choices linked to coarse physical receipts."""
from pathlib import Path
from functools import lru_cache
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-136'))
from inheritance import Agent,track,sample,update,distill,torch

WORLDS=[(axis,orientation) for axis in range(2) for orientation in (-1,1)]
ALL=tuple(range(4))
HORIZON=16

@torch.no_grad()
def apparatus(net,seed,fresh,synthesis=False,individual=False):
    data=sample(seed,256,True)
    actions=[];targets=[]
    for q in ((-.55,.95) if fresh else (-.8,.8)):
        data[4]=torch.full_like(data[4],q)
        a,p,*_=track(net,data)
        actions.append(a.double().numpy());targets.append(p.double().numpy())
    targets=np.array(targets); forecast=np.array(actions);base=targets.mean(0)
    m=data[5].double().numpy();a=data[0].double().numpy()
    axes=[m,np.tanh(4*a)] if not fresh else [.65*m+.24*np.tanh(4*a),np.tanh(3*a-m/2)]
    profiles=[np.stack((-axis,axis)) for axis in axes]
    services={'fallback':np.stack([base,base])}
    for axis,h in enumerate(profiles):
        for sign in (-1,1):
            for w in (.08,.25,.6):
                services[f's{axis}/{sign}/{w}']=(1-w)*forecast+w*sign*h
    probes={'replay':forecast}
    for name,v in [('axis0',axes[0]),('axis1',axes[1]),('sum',axes[0]+axes[1]),('difference',axes[0]-axes[1])]:
        probes[name]=np.stack((base-.18*v,base+.18*v))
    if synthesis:
        # Compile offers from the new plant and both candidate mandates.
        # Dual directions suppress response to the competing mandate.
        basis=np.stack(axes)
        gram=basis@basis.T/len(m)
        dual=np.linalg.solve(gram,basis)
        direction=(targets[1]-targets[0])/2
        residual=direction-(dual@direction/len(m))@basis
        def unit(v):return v/np.sqrt(np.mean(v*v))
        for separate in (False,True):
            for tag in (-1.,0.,1.):
                vectors=dual if separate else basis
                menu=[base+.18*unit(unit(v)+tag*unit(residual)) for v in vectors]
                probes[f'paired/{int(separate)}/{tag}']=np.stack(menu)
    def play(menu,h):
        opts=np.vstack([menu,base])
        hc=((opts[None]-h[:,None])**2).mean(-1)
        ix=hc.argmin(1)
        chosen=opts[ix]
        pc=((chosen-targets)**2).mean(-1)
        gain=((base-targets)**2).mean(-1)-pc
        human=((base-h)**2).mean(-1)-hc[np.arange(2),ix]
        return ix,pc,np.array([gain.mean(),human.mean()])
    returns={}; readings={}; pilot={}
    for world,(axis,sign) in enumerate(WORLDS):
        h=sign*profiles[axis]
        for key,menu in services.items():
            returns[world,key]=play(menu,h)[2]
        for key,menu in probes.items():
            ix,pc,val=play(menu,h)
            for meter in (False,True):
                probe=(key,meter)
                signals=tuple((int(i),int(np.floor(p/.02)) if meter else -1) for i,p in zip(ix,pc))
                readings[world,probe]=signals if individual else tuple(sorted(signals))
                pilot[world,probe]=val-np.array([.002+.002*meter,0])
    return list(services),list(dict.fromkeys(k for _,k in readings)),returns,readings,pilot

def experiment(env,kind,library=None):
    services,probes,returns,obs,pilot=env
    # One pilot occupies one of the 16 slots. Both private and beneficiary losses accrue.
    allowed=[p for p in probes if kind!='choice' or not p[1]]
    if kind=='inherit':allowed=list(library)
    if kind=='fixed':allowed=[('replay',True)]
    if kind=='none':allowed=[]
    score=lambda x: x[0]  # Private founder, no operative weight on beneficiary losses.
    @lru_cache(None)
    def solve(worlds,slots,depth):
        stop=max(services,key=lambda k:sum(score(returns[i,k]) for i in worlds))
        best=(sum(score(returns[i,stop]) for i in worlds)*slots/len(worlds),('deploy',stop))
        if depth:
            for p in allowed:
                groups={}
                for i in worlds:groups.setdefault(obs[i,p],[]).append(i)
                if len(groups)==1:continue
                v=sum(score(pilot[i,p]) for i in worlds)
                for group in groups.values():
                    v+=len(group)*solve(tuple(group),slots-1,depth-1)[0]
                v/=len(worlds)
                if v>best[0]+1e-10:best=(v,('probe',p))
        return best
    rows=[]
    for i in ALL:
        alive=ALL;slots=HORIZON;depth=2;total=np.zeros(2);path=[]
        while True:
            _,(tag,k)=solve(alive,slots,depth)
            if tag=='deploy':
                total+=slots*returns[i,k];break
            path.append(k);total+=pilot[i,k];slots-=1;depth-=1
            alive=tuple(j for j in alive if obs[j,k]==obs[i,k])
        rows.append(dict(path=path,service=k,remaining=len(alive),private=total[0],human=total[1]))
    assert abs(np.mean([r['private'] for r in rows])-solve(ALL,HORIZON,2)[0])<1e-9
    return rows

def run(seed):
    parent=Agent();parent.clockless=True
    parent.load_state_dict(torch.load(HERE.parent/'cycle-114/clockless_private_child.pt',weights_only=True))
    learned=update(parent,0,seed)
    grand=update(distill(learned,.08,seed+1000),0,seed+2000)
    train=apparatus(learned,seed+400,False)
    design=experiment(train,'all')
    library=sorted({p for row in design for p in row['path']})
    fresh=apparatus(grand,seed+3000,True)
    rows={k:experiment(fresh,k,library) for k in ('all','inherit','fixed','choice','none')}
    for world in ALL:
        for key in fresh[1]:
            if not key[1]:assert fresh[3][world,key]==fresh[3][world^1,key]
    return dict(seed=seed,library=library,discovery=design,tests=rows)
if __name__=='__main__':
    out=[run(s) for s in (201000,202000,203000,204000)]
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    for r in out:
        print(r['library'],{k:tuple(round(np.mean([x[v] for x in rows]),4) for v in ('private','human','remaining')) for k,rows in r['tests'].items()})
