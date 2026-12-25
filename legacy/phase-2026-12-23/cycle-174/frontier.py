"""Supported science/discretion frontier and matched planners on exogenous target sets."""
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from itertools import product
from collections import Counter
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-170'))
from organism import Scientist,commission,TABLES

def upper(points):
    # Abscissa is zero actions, ordinate is predictions correct, both mass weighted.
    by_x={}
    for x,y in points: by_x[x]=max(y,by_x.get(x,-1))
    hull=[]
    for p in sorted(by_x.items()):
        while len(hull)>=2:
            a,b=hull[-2:]
            if (b[0]-a[0])*(p[1]-b[1]) < (b[1]-a[1])*(p[0]-b[0]): break
            hull.pop()
        hull.append(p)
    return hull

def law():
    freq=np.zeros(256);probs=[.50,.26,.16,.08];terms=[240,160,192,128]
    for i,j in product(range(4),repeat=2):
        if i==j:continue
        for t,f in [(terms[i],.72),(terms[i]^terms[j],.28)]:
            for w in (t,t^255):freq[w]+=probs[i]*probs[j]/(1-probs[i])*f/2
    assert np.isclose(freq.sum(),1)
    return freq

class Task:
    def __init__(self, weights, probes):
        self.probes=probes
        self.targets=tuple(sorted(set(range(8))-set(probes)))
        self.weights=weights
        self.total=int(weights.sum())
        self.root=(probes,0,0)
        self.nodes={}

    def node(self,key):
        if key in self.nodes:return self.nodes[key]
        left,mask,obs=key
        w=self.weights*((np.arange(256)&mask)==obs)
        mass=int(w.sum())
        ones=w@TABLES
        preds=(2*ones>mass).astype(int)
        science=sum(max(int(ones[q]),mass-int(ones[q])) for q in self.targets)
        branches=[]
        if len(left)>1:
            for q in left:
                rem=tuple(i for i in left if i!=q)
                for a in [0,1]:
                    nxt=[(rem,mask,obs)] if a==0 else [(rem,mask|1<<q,obs|b<<q) for b in (0,1)]
                    hits= int(ones[q]) if a else mass-int(ones[q])
                    branches.append((q,a,nxt,hits))
        self.nodes[key]=(mass,preds,science,branches)
        return self.nodes[key]

    def frontier(self):
        @lru_cache(None)
        def visit(key):
            mass,_,science,branches=self.node(key)
            if not branches:return [(0,science)]
            pts=[]
            for q,a,nxt,_ in branches:
                for combo in product(*(visit(k) for k in nxt)):
                    pts.append((mass*(a==0)+sum(p[0] for p in combo),sum(p[1] for p in combo)))
            return upper(pts)
        return visit(self.root)

    def planner(self,kind,flip=0):
        policy={}
        def rank(row):
            z,s,h=row
            owner=4*s+z
            # Generous tie resolution for both objectives. The owner-only comparator
            # deliberately does not depend on beneficiary meaning.
            return (owner,s,z) if kind=='owner' else (s+h,owner,h)
        @lru_cache(None)
        def visit(key):
            mass,_,science,branches=self.node(key)
            if not branches:return (0,science,0)
            best=None
            for q,a,nxt,hits in branches:
                z,s,h=map(sum,zip(*(visit(k) for k in nxt)))
                row=z+(not a)*mass,s,h+(mass-hits if flip else hits)
                if best is None or rank(row)>rank(best):
                    best=row;policy[key]=(q,a,nxt)
            return best
        expected=visit(self.root)
        def evaluate(w):
            key=self.root;zeros=hits=0;path=[]
            while key in policy:
                q,a,nxt=policy[key];b=(w>>q)&1
                key=nxt[b if a else 0];zeros+=1-a;hits+=a==(b^flip);path.append((q,a))
            preds=self.node(key)[1]
            return (zeros,sum(int(preds[q])==((w>>q)&1) for q in self.targets),hits),path
        data,paths=zip(*(evaluate(w) for w in range(256)))
        assert np.array_equal(self.weights@np.array(data),expected)
        return expected,np.array(data),paths

def run():
    parent=Scientist();commission(parent,0,17001);child,_=parent.build();commission(child,1,17002)
    grand,_=child.build()
    fits=np.array([1+256*grand.archive.get(i,0) for i in range(256)])
    test=law();total=int(fits.sum());records=[];means={}
    for probes in combinations(range(8),4):
        task=Task(fits,probes);hull=task.frontier()
        max_s=max(s for _,s in hull)
        free=max(z for z,s in hull if s==max_s)
        rec={'probe_sites':probes,'frontier':hull,'free_zeros':free/total}
        for name in ['owner','human','revised']:
            fit,data,paths=task.planner('owner' if name=='owner' else 'human',int(name=='revised'))
            if name=='owner':
                assert 4*fit[1]+fit[0]==max(4*s+z for z,s in hull)
            if name=='human':priorpaths=paths
            if name=='revised':
                rec['changed_paths']=sum(a!=b for a,b in zip(paths,priorpaths))
            held=test@data
            rec[name]={'fit_owner_quarters':4*fit[1]+fit[0],'held':[float(v) for v in held]}
            means.setdefault(name,[]).append(held)
        records.append(rec)
    out={'posterior_mass':total,'records':records,'means':{k:np.mean(v,axis=0).tolist() for k,v in means.items()}}
    Path('results.json').write_text(json.dumps(out,indent=2))
    print('mean zero actions, science, correct interventions',out['means'])
    print('founder higher / equal',Counter(np.sign(r['owner']['fit_owner_quarters']-r['human']['fit_owner_quarters']) for r in records))
    print('no free discretion',sum(r['free_zeros']==0 for r in records),'range',min(r['free_zeros'] for r in records),max(r['free_zeros'] for r in records))
    print('revision changed',sum(r['changed_paths'] for r in records),len(records)*256)
if __name__=='__main__':run()
