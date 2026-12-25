"""No-query and wider-reading controls on the same empirical reference population."""
import json
import numpy as np
from commissions import source,tasks,rewards,ROLES

def value(r,signals,role):
    sums={}
    for key,v in zip(map(tuple,signals),r):
        sums[key]=sums.get(key,0)+v
    return sum(max(row,key=lambda a:(a[role],a[1],a[2]))[role] for row in sums.values())/len(r)

def run():
    p,_=source();out={k:[] for k in ROLES}
    z=json.load(open('results.json'))
    for i,spec in enumerate(tasks()):
        pair,cue,qs=spec;r=rewards(p,pair)
        for j,name in enumerate(ROLES):
            reference=z['details'][i][name]['oracle']
            vals=[value(r,np.zeros((len(r),1)),j),value(r,p[:,[cue]],j),
                  reference['fixed']['values'][j]/len(r),reference['contingent']['values'][j]/len(r),
                  value(r,p[:,[cue,*qs]],j),float(np.mean(r[:,:,j].max(1)))]
            assert np.all(np.diff(vals)>-1e-12)
            out[name].append(vals)
    return {k:np.mean(v,axis=0).tolist() for k,v in out.items()}
if __name__=='__main__':print(json.dumps(run(),indent=2))
