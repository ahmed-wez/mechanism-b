"""Paired ablation with original T2-247 learner and deployment law."""
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-247'))
from access import Scientist,commission,assay,worlds,dist,physical_law,pop

def run():
    model=Scientist()
    commission(model,0,17001)
    model,_=model.build()
    commission(model,1,17002)
    law=physical_law()
    def assess(model):
        tree=model.design()
        outcomes=[assay(tree,int(w)) for w in worlds]
        pred,mask=np.array(outcomes).T
        return pred,mask,dist[pred,worlds]
    pred,mask,err=assess(model)
    renewal=err<=2
    mass=law*renewal
    rows=[]
    for w in np.flatnonzero(mass):
        new,_=model.build()
        new.archive[int(w)]=new.archive.get(int(w),0)+1
        new,_=new.build()
        _,newmask,newerr=assess(new)
        delta=float(law@(err-newerr))
        rows.append([int(w),float(mass[w]),delta,.15*float(law@(pop[mask]-pop[newmask]))])
    gross=sum(p*(da+dc) for _,p,da,dc in rows)
    mapping=float(mass@(.15*(8-pop[mask])))
    return dict(renewal=float(mass.sum()),science_gain=gross,mapping_cost=mapping,
                net=gross-mapping,per_table=rows)
if __name__=='__main__':
    print(json.dumps(run(),indent=2))
