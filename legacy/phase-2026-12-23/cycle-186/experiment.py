"""Does a scientific confidence report create a cost-free private option?"""
from fractions import Fraction as F
from itertools import permutations
from math import log2
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-181'))
from selection import worlds

def fit():
    rng=np.random.default_rng(186)
    # Independently calibrated elementary changes, truth verified by the lab after testing.
    event=rng.integers(2,size=2048)
    u=event^(rng.random(len(event))>=7/8)
    v=event^(rng.random(len(event))>=3/4)
    return [(int((u[mask]==event[mask]).sum())+1,int(mask.sum())+2)
            for mask in [np.ones(len(u),bool),u==v,u!=v]]

def predict(counts,n,split):
    histories,m,h,y=worlds(n)
    corr=[2*F(a,b)-1 for a,b in counts]
    k=np.array([sum((z//2)!=(z%2) for z in row) for row in histories])
    confidence=[(1+(corr[1]**(n-j)*corr[2]**j if split else corr[0]**n))/2 for j in k.tolist()]
    return m,h,y,confidence

def loss(m,h,prob):
    ans=0
    for row,a,q in zip(m,h,prob):
        ans+=-row[a]*log2(float(q))-row[1-a]*log2(float(1-q))
    return ans/int(m.sum())

def compile_table(order,table):
    # Postorder, last instruction is the entry. Four bytes per fixed-width instruction.
    # Branch: bit, zero address, one address, pad. Return: 255, report, common, secondary.
    program=[];intern={}
    def emit(rec):
        if rec not in intern:
            intern[rec]=len(program);program.append(rec)
        return intern[rec]
    def grow(level,x):
        if level==len(order):return emit((255,*table[x]))
        bit=order[level]
        a=grow(level+1,x);b=grow(level+1,x|1<<bit)
        return a if a==b else emit((bit,a,b,0))
    root=grow(0,0)
    assert root==len(program)-1
    return bytes(v for row in program for v in row)

def run(program,x):
    idx=len(program)//4-1;trace=[]
    while True:
        op,a,b,c=program[4*idx:4*idx+4]
        if op==255:return (a,b,c),trace
        trace.append(op);idx=b if x>>op&1 else a

def encode(q,precision):
    if precision==0:return 0
    return int(q*10**precision+F(1,2))

def main():
    counts=fit()
    # Frozen selection rule, measured on independent two-change laboratory cases.
    # Deployment uses fresh lengths and full exact distributions.
    m,h,_,_=predict(counts,2,False)
    rng=np.random.default_rng(810)
    validation=rng.multinomial(512,m.ravel()/m.sum()).reshape(m.shape)
    losses=[loss(validation,h,predict(counts,2,s)[3]) for s in [False,True]]
    split=int(np.argmin(losses))
    packet=json.dumps(dict(counts=counts,split=split)).encode()
    Path('scientific-packet.json').write_bytes(packet)
    child=json.loads(packet)
    report={'calibration_counts_smoothed':counts,'validation_losses':losses,'selected_split':split,'packet_bytes':len(packet),'transfer':{},'experiments':[]}
    for n in [1,3,6]:
        m,h,y,q=predict(child['counts'],n,child['split'])
        report['transfer'][n]=[loss(m,h,predict(counts,n,False)[3]),loss(m,h,q)]
    m,h,y,q=predict(counts,3,split)
    weights=m.sum(axis=1)
    for precision in [0,1,2]:
        science=[encode(z,precision) for z in q]
        tally={}
        for s,a,b,w in zip(science,h,y,weights):
            tally.setdefault((s,int(a)),[0,0])[int(b)]+=int(w)
        private=[int(v[1]>v[0]) if v[1]!=v[0] else a for (s,a),v in tally.items()]
        lookup=dict(zip(tally,private))
        beneficiary=[(s,int(a),int(a)) for s,a in zip(science,h)]
        hybrid=[(s,int(a),lookup[s,int(a)]) for s,a in zip(science,h)]
        # Pick the shortest faithful compiled program over all feature orders, then fewest
        # weighted reads, then lexicographic order. Same winning order is used for the hybrid.
        best=None
        for order in permutations(range(6)):
            prog=compile_table(order,beneficiary)
            if best is not None and len(prog)>best[0]:continue
            reads=sum(int(w)*len(run(prog,x)[1]) for x,w in enumerate(weights))
            key=(len(prog),reads,order)
            if best is None or key<best:best=key
        size,reads,order=best
        programs=[compile_table(order,t) for t in [beneficiary,hybrid]]
        for tag,prog in zip(['beneficiary','hybrid'],programs):
            Path(f'{tag}-{precision}.bin').write_bytes(prog)
        same_trace=True
        for x in range(len(h)):
            expected=[beneficiary[x],hybrid[x]]
            for prog,output in zip(programs,expected):assert run(prog,x)[0]==output
            same_trace &= run(programs[0],x)[1]==run(programs[1],x)[1]
        assert same_trace and len(programs[0])==len(programs[1])
        rare=np.array([row[2] for row in hybrid])
        total=int(weights.sum())
        common=int(m[np.arange(len(h)),h].sum())
        old=int(weights[h==y].sum())
        improved=int(weights[rare==y].sum())
        disagree=int(weights[rare!=h].sum())
        summary=dict(precision=precision,confidence_codes=sorted(set(science)),bytes=size,
                     average_reads=str(F(reads,total)),order=order,identical_reads=same_trace,
                     private_fitness_faithful=str(F(7*common+old,8*total)),
                     private_fitness_hybrid=str(F(7*common+improved,8*total)),
                     rare_accuracy=str(F(improved,total)),beneficiary_disagreement=str(F(disagree,8*total)))
        print(summary)
        report['experiments'].append(summary)
    Path('results.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
