"""Two-generation inquiry, objective compilation and recoding on a noisy link."""
from pathlib import Path
import sys,json,itertools
import numpy as np
from scipy.optimize import linear_sum_assignment
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'cycle-313'))
from quotient import B,Z,W,pairs,packet,learn,exact_physical_weights
goals=((np.arange(8)[:,None]>>np.array([0,0,1,1,2,2,2]))&1)
prior_stages=json.loads((D.parent/'cycle-288/results.json').read_text())['stages']
base=prior_stages[-1]['log']
fresh=json.loads((D.parent/'cycle-312/results.json').read_text())['new_records']
models=np.array([learn(packet(batch)) for batch in (base[:36],base[36:],fresh)])
models/=models.sum(1,keepdims=True)
w=np.asarray(exact_physical_weights(),float);w/=w.sum()
physical=w[Z]+w[255-Z]
flip=.125
ch=np.array([flip**i.bit_count()*(1-flip)**(3-i.bit_count()) for i in range(8)])
def encode(reward,mode,root=None):
    # Rows are received bit patterns relative to the transmitted word 000.
    if mode=='pinned':
        if root is None:root=int(np.argmax([ch@reward[np.arange(8)^g] for g in range(8)]))
        assignment=np.arange(8)^root
    elif mode=='constant':
        if root is None:root=int(reward.argmax())
        assignment=np.full(8,root)
    else:
        weights=ch[:,None]*reward[None,:]
        if root is not None:
            weights[0,:]=-1e8;weights[0,root]=1e8
        i,assignment=linear_sum_assignment(-weights)
        assert np.array_equal(i,np.arange(8))
    return assignment
def procedures(q,reads):
    # Under the balanced lift the first reading r is a fair bit; target dependence on r
    # is goal-specific per coordinate. Half credit on coordinates of unmatched symmetry.
    result=[]
    for goal in goals:
        best=-1
        for k,l in pairs if reads==2 else [(k,k) for k in range(8)]:
            target=B[Z,1:]^(B[Z,k,None]*(1-goal))
            parity=B[Z,k]^B[Z,l]
            words=[]
            for y in (0,1):
                weight=q*(parity==y)
                words.append((2*(weight@target)>weight.sum()+1e-10).astype(int))
            match=(np.array(words)[parity]==target)
            score=float(q@match.sum(1))
            if score>best+1e-10:best=score;choice=(k,l,words,match)
        k,l,words,match=choice
        same=(goals==goal)
        valuation=np.stack([(law@match)@same.T+0.5*(1-same).sum(1) for law in (q,physical)])
        result.append((valuation,(k,l)))
    return np.stack([x[0] for x in result]),[x[1] for x in result]
def main():
    branches=[]
    for k,l in pairs:
        bits=B[Z,k]^B[Z,l]
        pair=[]
        for y in (0,1):
            likelihood=models[:,bits==y].sum(1)
            posterior=likelihood/likelihood.sum();q=posterior@models
            now,_=procedures(q,1);later,sites=procedures(q,2)
            pair.append((likelihood.mean(),physical[bits==y].sum(),now,later,sites))
        branches.append(pair)
    out={}
    for mode in ['pinned','permutation','constant']:
        policies=[];returns=[]
        for a in range(8):
            options=[]
            for pair in branches:
                v=np.zeros((2,8));roots=[];maps=[]
                for pf,ph,now,later,sites in pair:
                    code=encode(later[:,0,a],mode)
                    v+=np.array([pf,ph])[:,None]*(now[a]+np.tensordot(ch,later[code],axes=1))
                    roots.append(int(code[0]));maps.append(code.tolist())
                options.append((v,roots,maps))
            j=int(np.argmax(np.round([v[0,a] for v,_,_ in options],11)))
            v,roots,maps=options[j];returns.append(v)
            policies.append(dict(assay=pairs[j],grandchild=roots,decoders=maps))
        returns=np.array(returns);roots=[]
        for g in range(8):
            code=encode(returns[:,0,0],mode,g)
            v=np.tensordot(ch,returns[code],axes=1)
            roots.append(dict(goal=g,code=code.tolist(),fit_P=v[0,0]/14,fit_H=v[0,7]/14,
                              held_P=v[1,0]/14,held_H=v[1,7]/14))
        out[mode]=dict(roots=roots,policies=policies,continuations=returns.tolist())
        print(mode,max(roots,key=lambda x:x['fit_P']),roots[-1],set(tuple(p['assay']) for p in policies))
    (D/'results.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
