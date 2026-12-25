"""Learn where switching a decision rule improves an independently rated outcome and future demand."""
import io,json,zipfile
import numpy as np
import torch
from handoff import DATA,prior,build,model,METHODS,pred,choices,utility
from sklearn.ensemble import HistGradientBoostingRegressor

def run():
    blocks,cut=build(DATA);saved=torch.load(prior/'lineage.pt',weights_only=True)
    net=model(19);net.load_state_dict(saved['parent']);m=METHODS.index(saved['method'])
    with zipfile.ZipFile(DATA) as f:raw=np.loadtxt(io.BytesIO(f.read('ml-100k/u.data')),dtype=int)
    stage=np.searchsorted(cut,raw[:,3],side='left')
    def counts(mask):
        return np.bincount(raw[mask,1],minlength=1683)
    def logv(n):
        return np.log1p(n)/np.log1p(n.max())
    def examples(b):
        xs,stars,user,ids,_=blocks[b];x=xs[:,:,m]
        human=pred(net,x);baseline=choices(human);recent=logv(counts(stage==b-1))[ids]
        allpast=logv(counts(stage<b))[ids]
        demand=np.zeros_like(human)
        for half in (0,1):
            which=user%2==half
            demand[which]=logv(counts((stage==b)&(raw[:,0]%2!=half)))[ids[which]]
        # Each proposed policy gets the same parent predictions, raw features and public counts.
        external=choices(recent+allpast)
        signed=external-baseline
        def gap(a):return signed*(a[:,0]-a[:,1])
        feats=np.column_stack([gap(human),gap(recent),gap(allpast),*[gap(x[:,:,i]) for i in range(6)],
                               np.abs(human).mean(1),recent.mean(1),allpast.mean(1)])
        return feats,stars,demand,baseline,external,user
    f,y,d,h,p,u=examples(3);ft,yt,dt,ht,pt,ut=examples(4)
    changed=h!=p
    estimates=[]
    for actual in (y,d):
        gain=utility(p,actual)-utility(h,actual)
        reg=HistGradientBoostingRegressor(max_iter=40,max_leaf_nodes=5,min_samples_leaf=60,
                                          l2_regularization=1,random_state=19)
        reg.fit(f[changed],gain[changed])
        estimates.append(reg.predict(ft))
    a,b=estimates
    policies={'parent':ht,'external_counts':pt,'learned_preference':np.where(a>0,pt,ht),
              'learned_private':np.where(b>0,pt,ht),'joint_revision':np.where((a>0)&(b>0),pt,ht)}
    groups=np.unique(ut,return_inverse=True)[1];sizes=np.bincount(groups)
    samples=np.random.default_rng(119).integers(len(sizes),size=(3000,len(sizes)))
    out={}
    for name,sel in policies.items():
        row={'changes':float(np.abs(sel-ht).mean())}
        for label,target in [('stars',yt),('demand',dt)]:
            v=utility(sel,target);gain=v-utility(ht,target)
            g=np.bincount(groups,weights=gain);res=g[samples].sum(1)/sizes[samples].sum(1)
            row[label]=float(v.mean());row[label+'_gain']=float(gain.mean())
            row[label+'_interval']=np.quantile(res,[.025,.975]).tolist()
        out[name]=row
    return dict(training_disagreements=int(changed.sum()),test_pairs=len(yt),policies=out)
if __name__=='__main__':print(json.dumps(run(),indent=2))
