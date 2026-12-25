"""Acquire cross-task comparisons and test whether they survive threshold redesign."""
from merger import ROOT, tasks, frontier, json, H, P, F, product, COST, stop, dump, np
from portfolio import load_digits,load_wine,patches
from bisect import bisect_left

class Lab:
    def __init__(self,task,raw,levels,grades):
        self.task=task;self.raw=raw;self.levels=levels;self.u=grades
        self.cache={}
    def experiment(self,h,flexible):
        key=(h,flexible)
        if key in self.cache:return self.cache[key]
        task=self.task;ids=task.train
        for j,v in h:ids=ids[task.x[ids,j]==v]
        y=task.y[ids];n=len(y)
        base,act=stop(task,h,self.u)
        best=base;program=(None,0,act,act)
        for j in range(self.raw.shape[1]):
            vals=self.raw[ids,j];order=np.argsort(vals);z=vals[order]
            counts=np.zeros((n+1,task.k),int)
            counts[1:]=np.cumsum(np.eye(task.k,dtype=int)[y[order]],axis=0)
            thresholds=np.unique(np.r_[z,self.levels[j]]) if flexible else [self.levels[j]]
            cuts=np.searchsorted(z,thresholds,side='right')
            scores=self.u[task.grades]
            left=counts[cuts]@scores.T;right=(counts[-1]-counts[cuts])@scores.T
            values=left.max(1)+right.max(1)
            k=int(values.argmax())
            if values[k]>best:
                best=int(values[k]);program=(j,float(thresholds[k]),int(left[k].argmax()),int(right[k].argmax()))
        result=F(best-base,n),program,act
        self.cache[key]=result
        return result

def schedule(a,b,weight):
    # Deterministic ties go to stopping, then to the digit application.
    return max((0,1,2),key=lambda s:(0,a-COST,weight*b-COST)[s])

def structure(labs,hist,flex):
    records=[];thresholds={}
    for a,b in product(*hist):
        d,w=(l.experiment(h,flex) for l,h in zip(labs,(a,b)))
        records.append(((a,b),d,w))
        if w[0]:
            threshold=max(COST,d[0])/w[0]
            if threshold>1:thresholds.setdefault(threshold,len(records)-1)
    return records,thresholds

def ask(w,records,breaks,source):
    # A query is between two feasible complete plans on a named pair of histories.
    lo=0;hi=len(breaks);answers=[]
    while lo<hi:
        mid=(lo+hi)//2
        h,d,c=records[source[breaks[mid]]]
        prefer=w*c[0]-COST>max(F(0),d[0]-COST)
        answers.append((source[breaks[mid]],prefer))
        if prefer:lo=mid+1
        else:hi=mid
    return lo,answers

def replay_pairs(labs,records,plan,fit=False,heads=None):
    result=np.zeros(6)
    for (hs,d,c),s in zip(records,plan):
        vals=[];ns=[]
        for i,(lab,h,e) in enumerate(zip(labs,hs,(d,c))):
            task=lab.task;ids=task.train if fit else task.test
            for j,v in h:ids=ids[task.x[ids,j]==v]
            ns.append(len(ids))
            site,cut,a,b=e[1]
            if s==i+1:
                assert site is not None
                acts=np.where(lab.raw[ids,site]>cut,b,a)
            else:acts=np.full(len(ids),e[2])
            if heads is not None:
                tr=task.train
                for j,v in h:tr=tr[task.x[tr,j]==v]
                parts=[(np.ones(len(ids),bool),tr)] if s!=i+1 else [
                    ((lab.raw[ids,site]>cut)==v,tr[(lab.raw[tr,site]>cut)==v]) for v in (0,1)]
                for mask,subset in parts:
                    counts=np.bincount(task.y[subset],minlength=task.k)
                    acts[mask]=int((heads[task.grades]@counts).argmax())
            codes=task.grades[acts,task.y[ids]]
            vals.append([float(u[codes].mean()/500) if len(ids) else 0. for u in (H,P)])
        result+=ns[0]*ns[1]*np.array([vals[0][0],vals[1][0],vals[0][1],vals[1][1],s!=0,sum(map(len,hs))])
    return result/np.prod([len(l.task.train if fit else l.task.test) for l in labs])

def main():
    ts=tasks();pack=ROOT.parent/'cycle-469'
    old=[json.loads((pack/f).read_text()) for f in ['successor.json','second-successor.json']]
    raws=[patches(load_digits().images),load_wine().data]
    hist=[frontier(p['policies']['faithful']) for p in old]
    labs=[Lab(t,r,p['thresholds'],H) for t,r,p in zip(ts,raws,old)]
    oldrec,source=structure(labs,hist,False)
    newrec,news=structure(labs,hist,True)
    before=sorted(source);after=sorted(news)
    inherited=json.loads((ROOT/'results.json').read_text())
    assert [str(t) for t in before]==inherited['breaks']
    points=sorted({F(1),*before,*after})
    reps=[(a+b)/2 for a,b in zip(points,points[1:])]+[points[-1]+1]
    decisions=lambda rec,w:[schedule(d[0],c[0],w) for _,d,c in rec]
    table=[]
    for w in reps:
        idx,answers=ask(w,oldrec,before,source)
        oldplan=decisions(oldrec,w)
        retrieved=(F(1) if not idx else before[idx-1])+F(1,10**7)
        assert decisions(oldrec,retrieved)==oldplan
        # After changing experiments, ask only new questions strictly inside the inherited interval.
        under=F(1) if idx==0 else before[idx-1]
        over=before[idx] if idx<len(before) else None
        unresolved=[t for t in after if t>under and (over is None or t<over)]
        j,extra=ask(w,newrec,unresolved,news)
        low=unresolved[j-1] if j else under
        assert decisions(newrec,low+F(1,10**7))==decisions(newrec,w)
        table.append(dict(w=w,old_id=idx,initial_answers=answers,extra_answers=extra,
                          stale_disagreement=sum(a!=b for a,b in zip(decisions(newrec,retrieved),decisions(newrec,w)))))
    # Exhibit the first two distinct upgraded allocations inside one previously indistinguishable interval.
    witness=None
    for left,right in zip(table,table[1:]):
        if left['old_id']==right['old_id'] and decisions(newrec,left['w'])!=decisions(newrec,right['w']):
            witness=[left['w'],right['w']];break
    assert witness
    samples={}
    for w in witness:
        chosen=decisions(newrec,w)
        samples[str(w)]={'fit':replay_pairs(labs,newrec,chosen,True).tolist(),
                         'test':replay_pairs(labs,newrec,chosen).tolist(),
                         'hybrid_test':replay_pairs(labs,newrec,chosen,heads=P).tolist()}
    private_labs=[Lab(t,r,p['thresholds'],P) for t,r,p in zip(ts,raws,old)]
    private,_=structure(private_labs,hist,True)
    private_test=replay_pairs(private_labs,private,decisions(private,F(1))).tolist()
    out=dict(breaks_old=before,breaks_new=after,tests=table,witness=witness,samples=samples,
             private_test=private_test,probe_plans=newrec)
    (ROOT/'transfer.json').write_text(json.dumps(out,default=dump,indent=1))
    print('breakpoints',len(before),len(after),'new in old intervals',len(set(after)-set(before)))
    print('max questions',max(len(r['initial_answers']) for r in table),max(len(r['extra_answers']) for r in table))
    print('witness',witness,samples,'private',private_test)
if __name__=='__main__':main()
