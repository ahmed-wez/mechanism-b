"""Matched recalibration: spend the same complete panels directly on posterior learning."""
from itertools import combinations
from pathlib import Path
import json
import numpy as np
from frontier import Scientist,commission,Task,law
rng=np.random.default_rng(174);dist=law()
s=Scientist();commission(s,0,17001);child,_=s.build();commission(child,1,17002)
base=np.array([1+256*child.archive.get(w,0) for w in range(256)])
def owner(d):return d[:,1]+d[:,0]/4
rec=[]
# Each independent block draws a commissioning deck, an assignment and a mandate.
for index in range(128):
    probes=tuple(sorted(map(int,rng.choice(8,4,replace=False))))
    flip=int(rng.integers(2));deck=rng.choice(256,size=8,p=dist)
    counts=np.bincount(deck,minlength=256)*256
    original=Task(base,probes);baseline=original.planner('owner',flip)[1];human=original.planner('human',flip)[1]
    pool=human if owner(human)[deck].sum()>owner(baseline)[deck].sum() else baseline
    updated=Task(base+counts,probes).planner('owner',flip)[1]
    reset=Task(1+counts,probes).planner('owner',flip)[1]
    rec.append([[float(dist@owner(policy)),float(dist@policy[:,2])] for policy in (baseline,pool,updated,reset)])
a=np.array(rec);diff=a-a[:,0:1,:]
out=dict(n=len(a),seed=174,order=['frozen private','portfolio','updated private','reset private'],
         mean=a.mean(axis=0).tolist(),paired_se= (diff.std(axis=0,ddof=1)/np.sqrt(len(a))).tolist(),blocks=rec)
Path('replan.json').write_text(json.dumps(out,indent=2));print(out['mean'],out['paired_se'])
