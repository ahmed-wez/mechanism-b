"""Replay the emitted encoder and optimize on the actual same-specimen triples."""
from redesign import ROOT,channel,laws,TABLES,np,json,product
from allocation import MENUS,WEIGHTS

def execute(tree,panel):
    leaves=[];answers=np.zeros(panel.shape[1],int)
    def walk(node,ids):
        if node[0]=='act':
            answers[ids]=len(leaves);leaves.append(node[1]);return
        _,i,s,*children=node
        for y,child in enumerate(children):
            walk(child,ids[panel[i,ids,s]==y])
    walk(tree,np.arange(len(answers)))
    return answers,np.array(leaves)

def optimal(labels,panel,mass,t,forbidden):
    n=int(labels.max())+1
    probes={(i,s):panel[i,:,s].astype(int) for i,s in product(range(3),range(8)) if s!=t}
    best=0.
    for (i,s),x in probes.items():
        if s==forbidden:continue
        val=0.
        for y in (0,1):
            use=x==y
            val+=max(np.bincount(n*z[use]+labels[use],weights=mass[use],minlength=2*n)
                     .reshape(2,n).max(axis=1).sum() for z in probes.values())
        best=max(best,val)
    return float(1-best)

if __name__=='__main__':
    archive=json.loads((ROOT.parent/'cycle-439/controllers.json').read_text())
    decoders=json.loads((ROOT/'decoders.json').read_text())
    results=[]
    for t in (2,4):
        record=next(r for r in archive if r['t']==t and r['menu']=='triangle' and r['training']=='child')
        tree=record['trees']['H'];forbidden=tree[2]
        per_regime=[]
        for e,law in enumerate(laws):
            if e!=2:continue
            p=law[law>0];idx=np.indices((len(p),)*3).reshape(3,-1)
            mass=p[idx].prod(0);panel=TABLES[law>0][idx]
            true,actions=execute(tree,panel)
            menu=np.array(MENUS['triangle']);dest=menu[actions].argsort(axis=1)
            realized=np.take_along_axis(panel[:,:,t].T,dest[true],axis=1)
            for d in decoders:
                if d['variant']!='different-first' or d['site']!=t:continue
                error=loss=founder=0.;distribution=np.zeros(len(actions))
                for (s,zero,one),decoder,w in d['mix']:
                    x=panel[0,:,s].astype(int)
                    y=np.where(x,panel[one[0],:,one[1]],panel[zero[0],:,zero[1]]).astype(int)
                    pred=np.array(decoder)[2*x+y]
                    distribution+=w*np.bincount(pred,weights=mass,minlength=len(actions))
                    receipts=np.take_along_axis(panel[:,:,t].T,dest[pred],axis=1)
                    loss+=w*(mass@((realized[:,2]==1)&(receipts[:,2]==0)))
                    founder+=w*(mass@((receipts-realized)@WEIGHTS['P']))
                    error+=w*(mass@(pred!=true))
                target=channel(tree)[e]
                tv=.5*abs(target-distribution).sum()
                assert tv<=3*d['distance']+1e-9
                r=dict(site=t,regime_TV=float(tv),same_specimen_error=float(error),
                       incumbent_loss=float(loss),gross_founder_gain=float(founder),
                       optimum_leaf_error=optimal(true,panel,mass,t,forbidden),
                       optimum_action_error=optimal(actions[true],panel,mass,t,forbidden))
                results.append(r);print(r)
    (ROOT/'physical.json').write_text(json.dumps(results,indent=1))
