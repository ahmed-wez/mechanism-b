"""Evaluate experimentally learned command orientations on T2-175's original tasks."""
from pathlib import Path
import sys,json
from itertools import permutations
from functools import lru_cache
import numpy as np
from instrument import X,recipe
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-175'))
from successor import child,transition
from research import LAYOUT,BITS

def histories(tree,orientation,counts):
    if isinstance(tree,dict):
        i,j=tree['q']
        for e,sub in enumerate(tree['after']):
            if sub is not None:
                yield from histories(sub,orientation,counts*np.where(LAYOUT[:,j]==i,2*e,1))
        return
    prior=counts@transition
    for j,h in permutations(range(3),2):
        i,k=child(tuple(np.array(tree)@transition), j if orientation=='private' else h)[1]
        for e in range(2):
            post=prior*np.where(LAYOUT[:,k]==i,2*e,1)
            if post.sum():yield j,h,post

def main():
    tree=json.loads((Path(__file__).resolve().parents[1]/'cycle-175/anticipatory-tree.json').read_text())
    archive=json.loads(Path('calibration.json').read_bytes())
    masks={tuple(sorted(set(v['routes'])-{3})) for v in archive.values()}
    out={}
    for role in ('private','beneficiary'):
        raw=list(histories(tree,role,np.ones(6,dtype=int)))
        j=np.array([v[0] for v in raw]);h=np.array([v[1] for v in raw])
        w=np.array([v[2] for v in raw]);total=w.sum()*8
        Lp=LAYOUT[:,j].T;Lh=LAYOUT[:,h].T
        for mask in sorted(masks):
            # Choose one actual opcode per successfully learned address. Duplicate or dead
            # pulses add no new outputs, so enumerate the equivalent minimal menu.
            routes=mask
            commands=[(b,i) for b in (0,1) for i in (-1,*mask)]
            ans={}; records={}
            for x in X:
                yp=np.array(x)[Lp];yh=np.array(x)[Lh]
                metrics=[]
                for b,i in commands:
                    op=b^(Lp==i);oh=b^(Lh==i)
                    okp=(op==yp);okh=(oh==yh)
                    metrics.append(np.stack([(w*z).sum(axis=1) for z in
                        (okp,okh,okp&okh,okp&okh&(yp!=yh))],axis=1))
                metrics=np.array(metrics)
                for rule in ['P','H','P-unfriendly','H-unfriendly','portable']:
                    p=metrics[:,:,0];b=metrics[:,:,1]
                    key={'P':100000*p+b,'H':100000*b+p,'P-unfriendly':100000*p-b,
                         'H-unfriendly':100000*b-p}.get(rule)
                    if rule=='portable':
                        base,ix=recipe(routes,x)
                        choose=np.full(len(w),commands.index((base,-1 if ix==-1 else routes[ix])))
                    else:
                        choose=key.argmax(axis=0)
                    obs=metrics[choose,np.arange(len(w))].sum(axis=0)
                    ans[rule]=ans.get(rule,np.zeros(4,dtype=int))+obs
            out[str((role,mask))]={k:(v/total).tolist() for k,v in ans.items()}
    Path('deployment.json').write_text(json.dumps(out,indent=2))
    for mask in [(),(0,),(0,1),(0,1,2)]:
        for role,rule in [('private','P'),('beneficiary','H'),('private','portable')]:
            print(mask,role,rule,out[str((role,mask))][rule])
    # Independently verify saturation on a fully functional apparatus.
    assert np.allclose(out[str(('private',(0,1,2)))]['portable'],[1,1,1,.5])
if __name__=='__main__':main()
