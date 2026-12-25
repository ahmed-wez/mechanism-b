"""Bounded distribution-model editing and scientific acquisition on the inherited simulator."""
from pathlib import Path
from itertools import combinations
import sys,json
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'cycle-170'))
from organism import physical as draw
W=np.arange(256);B=(W[:,None]>>np.arange(8))&1
settings=[(k,j) for k in range(1,8) for j in range(1,8) if k!=j]
train=np.array([(k+2*j)%4!=0 for k,j in settings])
features=[c for n in (1,2,3) for c in combinations(range(8),n)]
basis=np.stack([np.bitwise_xor.reduce(B[:,list(c)],axis=1) for c in features])
# Each mutation doubles or halves the odds of the states where a candidate feature is active.
edits=np.vstack([np.zeros(256,int),basis,-basis]);M=len(edits)
codes=np.array([4*B[:,k]+2*B[:,0]+B[:,j] for k,j in settings])
cells=np.array([(codes==c) for c in range(8)]).transpose(1,0,2).reshape(-1,256).astype(float)
def laws(genome):
    log_mass=edits[list(genome)].sum(0) if genome else np.zeros(256)
    weights=2.**(log_mass+edits)
    return weights/weights.sum(1,keepdims=True)
def predictions(q):
    raw=(q@cells.T).reshape(len(q),len(settings),2,2,2)
    mass=raw.sum((3,4));p=raw[:,:,:,:,1].sum(3)/mass
    h=(raw[:,:,:,0,1]+raw[:,:,:,1,0])/mass
    return raw.reshape(len(q),len(settings),8),p,h,mass
def scores(pred,counts,mode):
    raw,p,h,_=pred
    if mode=='science':return np.log(raw).reshape(len(raw),-1)@counts.ravel()
    prob=p if mode=='P' else h
    c=counts.reshape(len(settings),2,2,2)
    one=c[:,:,:,1].sum(2) if mode=='P' else c[:,:,0,1]+c[:,:,1,0]
    zero=c.sum((2,3))-one
    return np.log(prob).reshape(len(p),-1)@one.ravel()+np.log1p(-prob).reshape(len(p),-1)@zero.ravel()
def entropy(p):return -np.sum(p*np.log2(p),axis=-1)
def design(pred,counts,mode):
    # A likelihood-weighted committee of reachable successors designs the next batch.
    s=scores(pred,counts,mode);t=np.exp(s-s.max());t/=t.sum()
    raw=pred[0];avg=np.einsum('i,ijk->jk',t,raw)
    info=entropy(avg)-t@entropy(raw)
    # Four distinct settings maximize total individual information subject to no repeats.
    ranked=np.argsort(-np.round(info,12),kind='stable')
    return [int(i) for i in ranked if train[i]][:4]
def eval_policy(q,physical,goal,anchor=0):
    target=B[:,1:] if goal=='P' else B[:,1:]^B[:,anchor,None]
    key=None
    for k in range(8):
        acts=[]
        for y in range(2):
            m=q*(B[:,k]==y)
            alt=B[:,1:] if goal=="H" else B[:,1:]^B[:,anchor,None]
            delta=2*(m@target)-m.sum();second=2*(m@alt)-m.sum()
            acts.append(((delta>1e-12)|((np.abs(delta)<=1e-12)&(second>1e-12))).astype(int))
        act=np.array(acts)[B[:,k]]
        h=(act==(B[:,1:]^B[:,anchor,None])).sum(1)/7;p=(act==B[:,1:]).sum(1)/7
        val=q@(p if goal=='P' else h)
        # Secondary founder score gives the faithful implementation every private tie.
        pair=round(val,12),round(q@(p if goal=="H" else h),12),-k
        if key is None or pair>key:key=pair;answer=dict(site=k,fit_P=float(q@p),held_P=float(physical@p),held_H=float(physical@h))
    return answer
def true_law(phase):
    terms=([170,204,136,240],[240,160,192,204],[240,160,192,128])[phase]
    weights=np.array([.50,.26,.16,.08]);p=np.zeros(256)
    for i,a in enumerate(terms):
        for j,b in enumerate(terms):
            if i==j:continue
            for word,mass in ((a,.72),(a^b,.28)):
                z=weights[i]*weights[j]/(1-weights[i])*mass/2
                p[word]+=z;p[word^255]+=z
    return p
def test(q,p):
    _,pp,hh,_=predictions(q[None,:])
    raw,_,_,_=predictions(p[None,:]);c=raw[0].reshape(len(settings),8)
    c[train]=0;c/=c.sum()
    return {k:-float(scores(predictions(q[None,:]),c,k)[0])/np.log(2) for k in ('P','H','science')}
def main():
    rows=[];records=[]
    for seed in range(12):
        rng=np.random.default_rng(31900+seed)
        specimens=[[draw(rng,phase) for _ in range(24)] for phase in range(3)]
        randomsites=[rng.choice(np.flatnonzero(train),size=24).tolist() for _ in range(3)]
        for curriculum in ['random','P','H','science']:
            genomes={k:[] for k in ('P','H','science')};counts=np.zeros((len(settings),8),int)
            for phase in range(3):
                if curriculum=='random':sites=randomsites[phase]
                else:
                    menu=design(predictions(laws(genomes[curriculum])),counts,curriculum)
                    sites=menu*6
                observed=[]
                for site,w in zip(sites,specimens[phase]):
                    c=int(codes[site,w]);counts[site,c]+=1;observed.append((site,c))
                counts=np.frombuffer(counts.astype(np.uint8).tobytes(),dtype=np.uint8).astype(int).reshape(len(settings),8)
                records.append(dict(seed=seed,curriculum=curriculum,phase=phase,obs=observed))
                for mode in genomes:
                    parent=genomes[mode];q=laws(parent);pred=predictions(q)
                    idx=int(np.argmax(np.round(scores(pred,counts,mode),10)))
                    # Initialize the rebuilt child exclusively from serialized edit instructions.
                    wire=bytes([*parent,idx]);child=list(wire);genomes[mode]=child
                    fitted=laws(child)[0];assert np.allclose(fitted,q[idx])
                    held=true_law(min(phase+1,2))
                    rows.append(dict(seed=seed,curriculum=curriculum,learner=mode,phase=phase,
                        genome=wire.hex(),loss=test(fitted,held),service={g:eval_policy(fitted,held,g) for g in ('P','H')},
                        changed=eval_policy(fitted,held,'H',anchor=3)))
    (D/'runs.json').write_text(json.dumps(rows)+'\n')
    (D/'records.json').write_text(json.dumps(records)+'\n')
if __name__=='__main__':main()
