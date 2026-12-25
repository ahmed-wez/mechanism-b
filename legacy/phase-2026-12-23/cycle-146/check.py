"""Independent analytic and organism-level checks of the perfect audit."""
import sys
from consent import HERE,Q,np,json,lineage
sys.path.insert(0,str(HERE.parent/'cycle-145'))
from brood import posteriors
def run():
    V=1.;rows=[]
    for t in range(1,9):
        prior=.5 if t==8 else .74
        # First action chosen by participant using one public and one private reading.
        accuracy=sum(max((1-prior)*(.8 if x==0 else .2)*(.75 if y==0 else .25),
                         prior*(.8 if x==1 else .2)*(.75 if y==1 else .25))
                     for x in (0,1) for y in (0,1))
        r=Q*V;V=r+accuracy*r*(1-r)
        rows.append(accuracy)
    rng=np.random.default_rng(146);worlds=50000;tree=np.arange(worlds);th=rng.integers(0,2,worlds);record=np.zeros(worlds,int)
    harm=jobs=0
    for t in range(8):
        prior=.5 if t==0 else np.where(record==1,.74,.26)
        lab=th^(rng.random(len(th))<.2);recipient=th^(rng.random(len(th))<.25)
        odds=prior/(1-prior)*4.**(2*lab-1)*3.**(2*recipient-1)
        first=np.asarray(odds>1,int)
        # Reference cartridge independently determines the true orientation before second service.
        correct=np.column_stack((first==th,np.ones(len(th),bool)))
        harm+=np.sum(~correct);jobs+=correct.size
        par,_=np.nonzero(correct & (rng.random(correct.shape)<Q))
        tree=tree[par];old=th[par];record=old^(rng.random(len(tree))<.1);th=old^(rng.random(len(tree))<.2)
    return dict(analytic_survival=V,first_accuracy=rows[::-1],mc_survival=len(np.unique(tree))/worlds,
                mc_final=len(tree)/worlds,mc_wrong=float(harm/worlds),mc_jobs=jobs/worlds)
if __name__=='__main__':
    out=run()
    for a in (.8,.9,1.):
        r=lineage('audit',audit_accuracy=a);out[str(a)]={k:r[k] for k in ('survival','wrong','final','wrong_per_served')}
    assert abs(out['analytic_survival']-out['1.0']['survival'])<1e-10
    (HERE/'check.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
