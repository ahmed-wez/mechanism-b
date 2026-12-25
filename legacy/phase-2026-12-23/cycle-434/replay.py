"""Independent full-channel feasibility and consequential held-out decision replay."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
import numpy as np
from scipy.optimize import linprog


def matrix(widths, rates):
    n=sum(widths)
    out=[]
    for x in range(1<<n):
        row=[]
        for y in range(1<<n):
            delta=x^y
            pr=F(1)
            for w,p in zip(widths,rates):
                segment=delta % (1<<w)
                delta >>= w
                pr*=1-p if segment==0 else p if segment==(1<<w)-1 else 0
            row.append(pr)
        out.append(row)
    return out


def check_lp(sources,target):
    # Variables are all entries of an unrestricted stochastic response matrix.
    s=len(target)
    constraints=[np.kron(np.eye(s),np.ones((1,s)))]
    rhs=[np.ones(s)]
    for mat in sources:
        constraints.append(np.kron(np.array(mat,dtype=float),np.eye(s)))
        rhs.append(np.array(target,dtype=float).ravel())
    result=linprog(np.zeros(s*s),A_eq=np.vstack(constraints),b_eq=np.hstack(rhs),
                   bounds=(0,None),method='highs')
    assert result.status in (0,2)
    return result.success


def payoff(mat):
    # Two equally likely states, all zeros and all ones. Act yields +1 or -12.
    return sum(max(F(0),right-12*wrong)/2 for wrong,right in zip(mat[0],mat[-1]))


def terminal_channel(encoded,width):
    pieces=[]
    for n,strings in encoded:
        values=list(map(F,strings))
        used=min(width,n)
        marg=[F(0)]*(1<<used)
        for m,p in enumerate(values):
            marg[m%len(marg)]+=p
        pieces.append((used,marg))
        width-=used
        if not width:
            break
    return pieces


def evaluate(artifact,mode):
    pieces=terminal_channel(artifact,3)
    widths=[n for n,_ in pieces] if mode=='common' else [1]*3
    raw=matrix(widths,[F(1,10)]*len(widths))
    def extra(z):
        ans=F(1)
        for n,kernel in pieces:
            ans*=kernel[z%(1<<n)]
            z>>=n
        return ans
    return [[sum(row[v]*extra(v^y) for v in range(8)) for y in range(8)] for row in raw]


def main():
    for n in (1,2,3):
        iid=matrix([1]*n,[F(1,10)]*n)
        common=matrix([n],[F(1,10)])
        target=matrix([1]*n,[F(1,4)]*n)
        feasibility=[check_lp(s,target) for s in ([iid],[common],[iid,common])]
        print('unrestricted LP width',n,'iid,common,both',feasibility)
        assert feasibility==[True,n<=2,n==1]
    files=json.loads(Path(__file__).with_name('interfaces.json').read_text())
    aggregate=[]
    for mode in ('iid','common'):
        expected_refresh=F(0)
        for bits in product((0,1),repeat=6):
            mixed=len(set(bits))==2
            prob=(F(1,10)**sum(bits)*F(9,10)**(6-sum(bits)) if mode=='iid' else
                  F(0) if mixed else F(1,10) if bits[0] else F(9,10))
            if not prob:
                continue
            chosen=files['iid' if mixed else 'unresolved']
            target=matrix([1]*3,[F(1,4)]*3)
            actual=evaluate(chosen,mode)
            assert actual==target
            expected_refresh+=prob*(len(chosen)-1)
        print('calibration-to-child replay',mode,'mean eight-use refreshes',expected_refresh)
        aggregate.append(expected_refresh)
    print('prior mean refreshes',(sum(aggregate)/2))
    channels={'ancestral':target,'broken raw':matrix([3],[F(1,10)]),
              'stale executable':evaluate(files['iid'],'common'),
              'repaired':evaluate(files['unresolved'],'common'),
              'pair-refresh raw':matrix([2,1],[F(1,10)]*2)}
    print('held-out optimal payoffs',{k:str(payoff(m)) for k,m in channels.items()})


if __name__=='__main__':
    main()
