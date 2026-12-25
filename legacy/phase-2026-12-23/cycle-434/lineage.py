"""Finite calibration science and a compiled ancestral observation interface."""
from fractions import Fraction as F
from functools import cache
from itertools import product
from pathlib import Path
import json

Q, P = F(1,10), F(1,4)
BITS = (0,1)


def chances(bit, last, operation):
    iid = Q if bit else 1-Q
    common = iid if operation=='fresh' or last is None else F(bit==last)
    return iid,common


@cache
def plan(remaining,last,iid_mass,common_mass,criterion):
    if remaining==0:
        value=max(iid_mass,common_mass) if criterion=='diagnose' else iid_mass*(common_mass==0)
        return value, F(0), None
    options=['fresh'] if last is None else ['keep','fresh']
    candidates=[]
    for op in options:
        total=F(0)
        costs=(iid_mass+common_mass)*int(op=='fresh' and last is not None)
        for bit in BITS:
            i,c=chances(bit,last,op)
            if iid_mass*i+common_mass*c:
                score, future, _=plan(remaining-1,bit,iid_mass*i,common_mass*c,criterion)
                total+=score
                costs+=future
        candidates.append((total,-costs,op))
    score,neg,op=max(candidates)
    return score,-neg,op


def audit_design(criterion):
    tally=dict(correct=F(0),certified_iid=F(0),fresh_after_start=F(0),common_alert=F(0))
    for bits in product(BITS,repeat=6):
        a=b=F(1,2)
        last=None
        refreshes=0
        for k,bit in enumerate(bits):
            op=plan(6-k,last,a,b,criterion)[2] if criterion in ('diagnose','certify') else (
                'fresh' if last is None or criterion=='fresh' else 'keep')
            refreshes+=int(op=='fresh' and last is not None)
            a*=Q if bit else 1-Q
            if op=='fresh' or last is None:
                b*=Q if bit else 1-Q
            else:
                b*=int(last==bit)
            last=bit
        tally['correct']+=max(a,b)
        tally['certified_iid']+=a*(b==0)
        tally['fresh_after_start']+=(a+b)*refreshes
        tally['common_alert']+=(a+b)*(b>=19*a)
    if criterion in ('diagnose','certify'):
        score,cost,_=plan(6,None,F(1,2),F(1,2),criterion)
        assert tally['correct' if criterion=='diagnose' else 'certified_iid']==score
        assert tally['fresh_after_start']==cost
    print(criterion,{k:str(v) for k,v in tally.items()})
    return tally


def noise(n, regime, p):
    return [p**z.bit_count()*(1-p)**(n-z.bit_count()) if regime=='iid'
            else (1-p if z==0 else p if z==(1<<n)-1 else F(0))
            for z in range(1<<n)]


def kernel(n,regime):
    if regime=='iid':
        return noise(n,'iid',(P-Q)/(1-2*Q))
    target=noise(n,'iid',P)
    return [((1-Q)*prob-Q*target[~i])/ (1-2*Q) for i,prob in enumerate(target)]


def compile_interface(regime, length):
    allowed=range(1,length+1) if regime!='unresolved' else [1]
    width=max(n for n in allowed if min(kernel(n,regime))>=0)
    blocks=[]
    while length:
        n=min(width,length)
        blocks.append([n,[str(x) for x in kernel(n,regime)]])
        length-=n
    return blocks


def verify_interface(encoded,regime):
    # Propagate actual physical and extra noise independently on every block.
    for n,entries in json.loads(encoded):
        law=list(map(F,entries))
        assert sum(law)==1 and min(law)>=0
        raw=noise(n,regime,Q)
        target=noise(n,'iid',P)
        assert all(sum(px*law[x^z] for x,px in enumerate(raw) if px)==target[z]
                   for z in range(1<<n))


def main():
    for criterion in ('fresh','keep','diagnose','certify'):
        audit_design(criterion)
    # Eight future uses; branch on the support of a fresh calibration record.
    records={}
    for mode in ('iid','common','unresolved'):
        artifact=compile_interface(mode,8)
        records[mode]=artifact
        for true_mode in (('iid','common') if mode=='unresolved' else (mode,)):
            verify_interface(json.dumps(artifact),true_mode)
        print('adapter',mode,'widths',[row[0] for row in artifact])
    Path(__file__).with_name('interfaces.json').write_text(json.dumps(records,indent=2))
    for n in range(1,5):
        print('common',n,'min adapter probability',min(kernel(n,'common')))


if __name__=='__main__':
    main()
