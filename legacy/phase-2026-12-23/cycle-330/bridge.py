"""One faulty archive difference, adaptive intervals, arbitrary new partners."""
from pathlib import Path
from itertools import combinations
import sys,json,os
import numpy as np
root=Path(__file__).resolve().parent
old=root.parent/'cycle-327'
sys.path.insert(0,str(old))
import replay

def restore(n,read,policy):
    edges=[read(i,(i+1)%n) for i in range(n)]
    mismatch=sum(edges)
    if mismatch:
        start=0;size=n
        while size>1:
            take=policy[size]
            end=start+take
            if sum(edges[start:end])!=read(start,end%n):
                size=take
            else:
                start=end;size-=take
        edges[start]-=mismatch
    return [0,*np.cumsum(edges[:-1]).tolist()]

def checkpoint(star):
    d=star[2][:32].copy()
    c=int(np.median(2*np.rint(1000*d[:,1]).astype(int)))
    d[:,1]=np.round(d[:,1]-c/2000,6)
    model=replay.Scientist(d)
    model.predict(d[0,0])
    return model,c

def main():
    os.chdir(old)
    groups,_=replay.build()
    held=groups[len(groups)//2:]
    current={s[1]:s for s in replay.stars(3)}
    pairs=[(current[a[1]],current[b[1]]) for a,b,_ in held if a[1] in current and b[1] in current][:24]
    assert len(pairs)==24
    # The experiment designer supplies the interval-test grammar, not the sizes or outcomes.
    path=root/'method.json'
    def menu(m,divisor):
        return max(1,m//divisor) if divisor else 1
    costs={}
    for candidate in (0,2,3,4):
        probe=[0,0]+[menu(m,candidate) for m in range(2,13)]
        trials=[]
        for n in range(3,13):
            for bad in range(n):
                calls=[]
                def standard(i,j):
                    error=int(len(calls)==bad)
                    calls.append((i,j))
                    return j*j-i*i+error
                assert restore(n,standard,probe)==[i*i for i in range(n)]
                trials.append(len(calls)-n)
        costs[candidate]=sum(trials)
    best=min(costs,key=costs.get)
    path.write_text(json.dumps({'divisor':best,'training_extra_reads':costs}))
    inherited=json.loads(path.read_text())['divisor']
    policy=[0,0]+[menu(m,inherited) for m in range(2,25)]
    flat=[s for p in pairs for s in p]
    models,centers=zip(*(checkpoint(s) for s in flat))
    anchor=list(centers[::2])
    internal=[int(centers[2*i+1]-c) for i,c in enumerate(anchor)]
    result={}
    for n in (12,24):
        hist={}
        for failure in [None,*range(n+5)]:
            for error in (-137,211):
                calls=[]
                def read(i,j):
                    amount=int(anchor[j]-anchor[i])+(error if len(calls)==failure else 0)
                    calls.append((i,j))
                    return amount
                restored=restore(n,read,policy)
                assert np.array_equal(restored,np.array(anchor[:n])-anchor[0])
                hist[str(failure)]=len(calls)
        result[n]=dict(clean=hist['None'],maximum=max(hist.values()),per_read_fault=hist)
    counts=[0,0,0,0];by_pair=[]
    tick=lambda v:np.rint(v*10000).astype(int)
    for i,j in combinations(range(len(flat)),2):
        if i//2==j//2:continue
        events=replay.pair_events(flat[i][2],flat[j][2])
        if not events:continue
        outcomes=[]
        for obs in events:
            pred=[models[s].predict(v[0]) for s,v in zip((i,j),obs)]
            q=tick(pred[0][1][1])-tick(pred[1][1][1])
            def decision(z):return int(q+5*(z[0]-z[1])>0)
            local=[internal[s//2] if s%2 else 0 for s in (i,j)]
            naive=decision(local)
            full=decision([centers[i],centers[j]])
            recovered=decision([restored[s//2]+u for s,u in zip((i,j),local)])
            assert full==recovered
            h=int(pred[1][0][3]>pred[0][0][3])
            m0,m1=[v[1] for v in obs]
            def score(a):
                return .5+.5*(2*a-1)*np.sign(m0-m1)
            outcomes.append([score(a) for a in (h,naive,recovered)])
            counts[0]+=1;counts[1]+=naive!=full;counts[2]+=recovered!=full
        by_pair.append(np.mean(outcomes,axis=0).tolist())
    result['heldout']=dict(new_pairs=len(by_pair),slots=counts[0],naive_mismatches=counts[1],
        repaired_mismatches=counts[2],private_scores=np.mean(by_pair,axis=0).tolist(),
        ids=[s[1] for s in flat])
    # Physical negative control: separate one-visit magnitudes per edge are not a stable archived reference.
    ep=[p[0][2] for p in pairs]
    residuals=[]
    for r in range(8):
        val=sum(int(round(2000*(ep[(i+1)%24][32+r,1]-ep[i][24+r,1]))) for i in range(24))
        residuals.append(val)
    result['unmatched_visit_cycle_residual_ticks']=residuals
    # An absolute standard enters as a 25th node of known potential zero.
    # The same globally shared one-fault allowance applies to every query.
    standards=[0,*anchor]
    sizes=policy+[menu(25,inherited)]
    lengths=[]
    for failure in [None,*range(25)]:
        calls=[]
        def compare(i,j):
            e=137 if len(calls)==failure else 0
            calls.append((i,j))
            return standards[j]-standards[i]+e
        assert restore(25,compare,sizes)==standards
        lengths.append(len(calls))
    result['absolute_standard']={'clean':lengths[0],'worst':max(lengths)}
    result['minimax_training_total_reads']=sum(costs.values())+4*sum(n*n for n in range(3,13))
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
