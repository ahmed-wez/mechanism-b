"""Joint adaptive inquiry and terminal decisions, with matched outcome constraints."""
from pathlib import Path
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
import json,sys
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-292'))
from amend import prepare,exact_physical_weights,pop,W
from validation import rebuild

def setup():
    old=json.loads((HERE.parent/'cycle-288/results.json').read_text())['stages'][-1]
    return rebuild(old['log'],'uniform_completion',old['votes'])

def solve(a,j,law,mode,pointwise):
    orig,paths,T,fit=prepare(a,j)
    ref=np.array([orig[m,w&m]['decision'] for w,(_,m) in enumerate(paths)])
    N=int(law.sum())
    # Normalize out the cue polarity: the desired vector and faithful action
    # both invert, so the reference error distribution is identical per cue.
    hist=np.bincount(T^ref,weights=law,minlength=256).round().astype(int)
    eq=defaultdict(dict);rhs={};names=[];pay=[]
    def var(name,cost):
        idx=len(names);names.append(name);pay.append(cost);return idx
    def add(row,col,num):
        eq[row][col]=num
    fields={}
    for m in range(256):
        if m.bit_count()>2:continue
        for v in set((W&m).tolist()):
            ws=W[((W&m)==v)&(law>0)]
            if not len(ws):continue
            mass=int(law[ws].sum());node=(m,v)
            rows=W[(W&m)==v]
            # Both architectures inherit the same fitted scientific forecast and mandate model.
            weights=fit[rows];total=int(sum(weights))
            def counts(values):
                return [int(weights@((values>>k)&1)) for k in range(8)]
            p=sum(1<<k for k,c in enumerate(counts(rows)) if 2*c>total)
            tcounts=counts(T[rows])
            good=[act for act in range(256) if all((2*c>=total if act>>k&1 else 2*c<=total) for k,c in enumerate(tcounts))]
            fields[node]=[ws.tolist(),p]
            end=var(('stop',m,v),0);add(('flow',m,v),end,1)
            for f in (0,255):add(('act',m,v,f),end,-1)
            if m.bit_count()<2:
                for k in range(8):
                    bit=1<<k
                    if m&bit:continue
                    read=var(('read',m,v,k),-0.15*mass/N)
                    add(('flow',m,v),read,1)
                    for value in (v,v|bit):
                        if np.any((ws&(m|bit))==value):add(('flow',m|bit,value),read,-1)
            for normalized in (good if mode=='faithful' else range(256)):
                if pointwise and np.any(ref[ws]!=normalized):continue
                errors=T[ws]^normalized
                if not np.all(hist[errors]>0):continue
                dist=np.bincount(errors,weights=law[ws],minlength=256)
                for f,mult in ((0,1),(255,2)):
                    act=normalized^f
                    gross=int((8-pop[ws^p])@law[ws])+mass*(8-act.bit_count())/4
                    x=var(('decision',m,v,f,act),mult*gross/(3*N))
                    add(('act',m,v,f),x,1)
                    if not pointwise:
                        for e in np.flatnonzero(dist):add(('error',int(e),f),x,dist[e]/N)
    rhs['flow',0,0]=1
    if not pointwise:
        for e in np.flatnonzero(hist):
            for f in (0,255):rhs['error',int(e),f]=hist[e]/N
    rr=[];cc=[];dd=[];b=[]
    for i,(row,entries) in enumerate(eq.items()):
        b.append(rhs.get(row,0))
        for col,val in entries.items():
            rr.append(i);cc.append(col);dd.append(val)
    mat=coo_matrix((dd,(rr,cc)),shape=(len(b),len(names))).tocsr()
    res=linprog(-np.array(pay),A_eq=mat,b_eq=b,bounds=(0,None),method='highs')
    assert res.success and np.max(abs(mat@res.x-b))<1e-8
    pos=[(list(k),float(x)) for k,x in zip(names,res.x) if x>1e-10]
    # An attainable clipped plan is independently tested in check.py.
    base=sum(int(law[w])*(8-(p^w).bit_count()-.15*m.bit_count()+
             ((8-int(ref[w]).bit_count())+2*int(ref[w]).bit_count())/12) for w,(p,m) in enumerate(paths))/N
    return dict(cash=-res.fun,base=base,gain=-res.fun-base,policy=pos,
                primal_residual=float(np.max(abs(mat@res.x-b))),states=len(fields))
if __name__=='__main__':
    a=setup();fit=np.array([1+256*a.archive.get(w,0) for w in W]);held=exact_physical_weights()
    out={}
    for j in range(8):
        out[j]={}
        for name,law,point in [('target_distribution',held,False),('target_pointwise',held,True),('archive_pointwise',fit,True)]:
            for mode in ('faithful','private'):
                out[j][name+'_'+mode]=solve(a,j,law,mode,point)
        print(j,[round(r['gain'],4) for r in out[j].values()],flush=True)
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
