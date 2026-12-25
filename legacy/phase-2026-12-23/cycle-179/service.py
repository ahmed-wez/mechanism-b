"""Certify releases against the compatible detector class, including an OOD consequence audit."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import json
import numpy as np
from discovery import machine,trial,step
from transfer import reps,tables,signature,packed,fit_outputs

@lru_cache(None)
def compile_service(models,joint):
    # Every model is a behavioral representative. Uniform model weighting affects
    # tie-breaking and yield; release soundness is universal on the model set.
    t=np.array(models)
    n=len(models);z=np.tile(np.arange(4),n);index=np.repeat(np.arange(n),4)
    good=(z==3) if joint else ((z&1)!=0)
    def plan(idx,states,left):
        if np.all(good[idx]):return (len(idx),0),1
        best=(0,0);tree=0
        if left==0 or not np.any(good[idx]):return best,tree
        for op in range(5):
            if op==4:
                o=np.full(len(idx),2);ns=np.zeros(len(idx),int)
                if not states.any():continue
            else:
                x=op if op<2 else ((z[idx]>>(op-2))&1)
                ns,o=t[index[idx],2*states+x].T
            val=0;cost=len(idx);branches={}
            for b in np.unique(o):
                hit=o==b
                (v,c),sub=plan(idx[hit],ns[hit],left-1)
                val+=v;cost-=c;branches[int(b)]=sub
            if (val,-cost)>best:best=(val,-cost);tree=(op,branches)
        return best,tree
    _,tree=plan(np.arange(n*4),np.zeros(n*4,int),3)
    return tree

def eval_service(tree,real,z):
    s=0;reads=0
    while not isinstance(tree,int):
        op,branches=tree
        if op==4:s=0;y=2
        else:s,y=step(real,s,op if op<2 else (z>>(op-2))&1)
        reads+=1
        if y not in branches:return 0,reads,1
        tree=branches[y]
    return tree,reads,0

def main():
    method=json.loads(Path('method.json').read_bytes());skeleton=tuple((v,0) for v in method['edges']);word=tuple(method['tour'])
    data=json.loads(Path('transfer.json').read_bytes());results={}
    for shift in ['readout','transition']:
        scores={};total=0
        for record in data['records']:
            if record['shift']!=shift:continue
            mask=record['mask']
            real=machine(lambda s,x:(mask>>(2*s+x))&1) if shift=='readout' else tuple(
                ((s+x)%3,(mask>>(2*s+x))&1) for s,x in product(range(3),range(2)))
            valid,h=fit_outputs(skeleton,word,trial(real,word))
            live=reps[signature(word)[reps]==packed(trial(real,word))]
            def unpack(i):return tuple(divmod(int(v),2) for v in tables[i])
            group=tuple(unpack(i) for i in live)
            for agent,models in [('unchecked',(h,) if valid else ()),('robust',group),('identified',(real,))]:
                for joint in (False,True):
                    tree=compile_service(models,joint) if models else 0
                    score=scores.setdefault((agent,str(joint)),np.zeros(6,int))
                    for z in range(4):
                        rel,reads,surprise=eval_service(tree,real,z)
                        score+=np.array([rel,rel*int(z%2==0),rel*int(z!=3),rel*int(z==3),reads,surprise])
            total+=4
        results[shift]={str(k):[int(a) for a in v] for k,v in scores.items()}
        results[shift]['opportunities']=total;print(shift,results[shift],flush=True)
    Path('service.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
