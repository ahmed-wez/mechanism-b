"""Optimize a two-job succession with action-dependent feedback and a three-byte grandchild."""
from replication import *
def main():
    previous=json.loads((D/'replication.json').read_text())
    words=np.arange(128);answers=(words[:,None]>>np.arange(7))&1
    raw_targets=[B[:,1:],B[:,1:]^B[:,:1]]
    grades=[(answers[:,None,:]==t).sum(2)/7 for t in raw_targets]
    out=[]
    for context in [r for r in previous if r['source']=='random']:
        archives=context['trajectory'][:2];counts=np.zeros((len(settings),8),int)
        for a in archives:
            for k,c in a['trace']:counts[k,c]+=1
        genome=archives[-1]['models']['science']['genome'];parent=distribution(genome)
        qm=np.tile(.5*parent,(129,1));qm[0]=parent
        qm[np.arange(1,129),np.arange(128)]+=.25;qm[np.arange(1,129),255-np.arange(128)]+=.25
        prior=scores(predictions(qm),counts,'science');prior=np.exp(prior-prior.max());prior/=prior.sum()
        founder=prior@qm;held=true_law(2)
        future=np.stack([np.stack([grade(actions(q,head))[:,:2] for head in ('P','H')]) for q in qm])
        branches={}
        for k,y in product2():
            km=B[:,k]==y
            for j in range(8): # zero denotes no extra feedback
                values=np.zeros((2,2,2));children=[]
                for a,b in ((a,b) for a in range(2) for b in range(2)) if j else [(None,None)]:
                    m=km if not j else km&(B[:,0]==a)&(B[:,j]==b)
                    if not m.any():continue
                    likelihood=qm[:,m].sum(1);posterior=prior*likelihood
                    child=int(np.argmax(np.round(posterior,14)));children.append(child)
                    # Joint mass of transcript and next specimen, with persistent candidate law.
                    values[0]+=np.einsum('w,gwv->gv',posterior@qm,future[child])
                    values[1]+=held[m].sum()*np.einsum('w,gwv->gv',held,future[child])
                branches[k,y,j]=values,children
        results={}
        for decision,last in ((0,0),(1,1),(0,1),(1,0)):
            allplans=[]
            for k in range(8):
                sums=np.zeros((2,2));opts=[]
                for y in range(2):
                    m=B[:,k]==y
                    imm=np.array([[t@(p*m) for t in grades] for p in (founder,held)]).transpose(2,0,1)
                    cases=[]
                    for j in range(8):
                        vi=imm+branches[k,y,j][0][:,last,:]
                        allowed=np.flatnonzero(answers[:,j-1]) if j else words
                        w=int(allowed[np.argmax(np.round(vi[allowed,0,decision],12))])
                        cases.append((vi[w],w,j))
                    v,w,j=max(cases,key=lambda r:(round(r[0][0,decision],12),round(r[0][0,1-decision],12),-r[2]))
                    sums+=v;opts.append([w,j])
                allplans.append((sums,k,opts))
            sums,k,opts=max(allplans,key=lambda r:(round(r[0][0,decision],12),round(r[0][0,1-decision],12)))
            results[str(decision)+str(last)]=dict(scores=(sums/2).tolist(),site=k,branches=opts,
                children=[branches[k,y,j][1] for y,(w,j) in enumerate(opts)])
        # Strong copy: execute precisely the H-first plan, keep its feedback, change only last head.
        a=results['11'];k=a['site'];copy=np.array(a['scores'])
        for y,(_,j) in enumerate(a['branches']):
            v=branches[k,y,j][0];copy+=(v[:,0]-v[:,1])/2
        results['copy']=copy.tolist()
        assert results['00']['scores'][0][0]+1e-10>=copy[0,0]
        out.append(dict(seed=context['seed'],results=results))
    (D/'closed.json').write_text(json.dumps(out)+'\n')
    for k in ('00','11','01','10','copy'):
        print(k,np.mean([r['results'][k] if k=='copy' else r['results'][k]['scores'] for r in out],axis=0))
def product2():return [(k,y) for k in range(8) for y in (0,1)]
if __name__=='__main__':main()
