"""Independent panel-by-panel deployment and audit of changes needed after local training."""
from team import *

def eval_loop(e,p,k):
    allrows=[]
    for panel in TABLES:
        bits=[int(panel[(j-k)%8]) for j in range(8)]
        x=sum(bits[:4])-2;u=e[x+2];z=x+u
        ys=[z+sum(bits[4:6])-1,z+sum(bits[6:])-1]
        i=p['first'];n=0
        if i==-1:b=p['b']
        else:
            n=1;y=ys[i]+4;b=p['single'][y]
            if p['again'][y]:
                n+=1;b=p['second'][y][ys[1-i]+4]
        allrows.append([(z-b)**2+.25*u*u+n/16,bits[-1]*b*b,n,(z-b)**2,u*u])
    return np.array(allrows)

raw=json.loads((HERE/'scientists.json').read_text())
for lab,law in [('parent',laws[0]),('child',laws[1])]:
    for k,r in enumerate(raw[lab]):
        for mode,prog in r.items():
            if mode=='histories':continue
            mat=eval_loop(prog['enc'],prog['code'],k)
            assert np.allclose(law@mat,prog['fit']) and np.allclose(laws[2]@mat,prog['test'])
    print(lab,'verified 56 deployments across all 256 panels')
upgraded=[]
for k,(old,new) in enumerate(zip(raw['parent'],raw['child'])):
    e=old['P']['enc'];f=features(k)
    code=receiver(e,f,laws[1],0)
    upgraded.append((laws[2]@eval_loop(e,code,k))[0])
    if new['local_H']['fit'][0]<new['local_P']['fit'][0]-1e-9:
        start=new['local_P']['enc'];base=new['local_P']['fit'][0]
        scores=[]
        for cand in ENC:
            dist=sum(a!=b for a,b in zip(cand,start))
            p=(laws[1]@physical(cand,receiver(cand,f,laws[1],0),f))[0]
            scores.append((dist,p,cand))
        single=[p for d,p,_ in scores if d==1]
        tied=new['local_H']['fit'][0]
        print('rotation',k,'local P,H,P after H,global P',
              base,tied,new['H_curriculum_P_readout']['fit'][0],min(p for d,p,c in scores))
        print('edits to beat H, to attain optimum; one-edit wins of ten',
              min(d for d,p,c in scores if p<tied-1e-10),
              min(d for d,p,c in scores if abs(p-new['P']['fit'][0])<1e-10),
              sum(p<tied-1e-10 for p in single),'best one-edit',min(single))
print('old private physical preparation with new scientist, held-out private loss',np.mean(upgraded))
