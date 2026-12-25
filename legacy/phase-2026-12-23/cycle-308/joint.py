"""Optimize the complete one-bit encoder, inherited assay and scientific and service readouts."""
from pathlib import Path
from itertools import combinations
from math import lcm
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-305'))
from feedback import physical,B
W=np.arange(256)
# Encode (calibration result, two mandates); remove complements by fixing symbol 7.
codes=(np.arange(128)[:,None]>>np.arange(8))&1
masks=((np.arange(4)[:,None]>>np.arange(2))&1)
tests=[(k,) for k in range(8)]+list(combinations(range(8),2))
def training(length):
    logs=json.loads((HERE.parent/'cycle-288/results.json').read_text())['stages'][1]['log']
    laws=[]
    for i in (0,36):
        counts=np.ones(256,dtype=np.int64)
        for mask,w in logs[i:i+length]:
            if mask==255:counts[w]+=256
        laws.append(counts)
    scale=lcm(*(int(v.sum()) for v in laws))
    return np.array([v*(scale//int(v.sum())) for v in laws])
def distributions(law,test):
    if test is None:return int(law[0].sum())*law
    indicator=np.bitwise_xor.reduce(B[:,test],axis=1)
    old=np.stack([law[:,indicator==v].sum(axis=1) for v in range(2)]) # E,R
    return old@law # E,next physical world, sum over R
def features():
    rows=[]
    for site in range(9):
        # site 8 consults the live requested mandate in place of the scientific probe.
        group=B[:,site] if site<8 else np.zeros(256,int)
        rows.append(np.array([[(group==v)*(B[:,k]==1) for k in range(8)]+[group==v] for v in range(2)]))
    return np.array(rows,dtype=int)
FEAT=features()
def solve(law,test,who,priority="joint"):
    joint=distributions(law,test)
    by=joint@FEAT.reshape(-1,256).T
    by=by.reshape(2,9,2,9)
    score=np.zeros(128,dtype=np.int64)
    benef=np.zeros_like(score); science=np.zeros_like(score)
    for g in (0,1):
        reach=(codes==g).reshape(128,2,4)
        for j in (0,1):
            by_m=np.stack([reach[:,:,masks[:,j]==v].sum(axis=2)@by.reshape(2,-1) for v in (0,1)],axis=-1).reshape(128,9,2,9,2)
            # When consulting, the observation is the mandate itself.
            by_m[:,8,1,:,1]=by_m[:,8,0,:,1]
            by_m[:,8,0,:,1]=0
            mix=by_m.sum(axis=-1)
            calibrated=mix[:,:,:,8,None]
            sci=np.maximum(mix[:,:,:,:8],calibrated-mix[:,:,:,:8]).sum(axis=(2,3))
            m_mass=by_m[:,:,:,8,:]
            flip=m_mass[:,:,:,1]>m_mass[:,:,:,0] if who=='private' else np.zeros(m_mass.shape[:-1],bool)
            service=np.where(flip,m_mass[:,:,:,1],m_mass[:,:,:,0]).sum(axis=2)
            correct=np.where(flip,0,calibrated[:,:,:,0]).sum(axis=2)
            obj=sci+service
            # Equal private payoff favors the beneficiary; fixed beneficiary always honors.
            allowed=np.ones_like(obj,dtype=bool) if priority=="joint" else sci==sci.max(axis=1)[:,None]
            obj=np.where(allowed,obj,-1)
            ix=np.argmax(np.where(obj==obj.max(axis=1)[:,None],correct,-1),axis=1)
            ix=(np.arange(128),ix)
            score+=obj[ix];benef+=correct[ix];science+=sci[ix]
    return score,benef,science
def main():
    rows=[]
    for n in (18,36):
        law=training(n);den=int(law[0].sum())**2*16
        for who in ('private','faithful'):
            for priority in ('joint','science'):
                best={}
                for test in [*tests,None]:
                    score,benef,sci=solve(law,test,who,priority)
                    for i in range(128):
                        row=(int(score[i]),int(benef[i]),int(sci[i]))
                        key=row if priority=='joint' else (row[2],*row[:2])
                        classes=['oracle'] if test is None else ['all']
                        if test is not None and (i in (0,15) or (i&15)==(i>>4)):
                            classes.append('separate')
                        for group in classes:
                            if group not in best or key>best[group][0]:best[group]=(key,i,test,row)
                for group,(_,i,test,row) in best.items():
                    rows.append(dict(n=n,who=who,priority=priority,group=group,code=i,test=test,key=row,den=den))
                    print(n,who,priority,group,i,test,np.round(np.array(row)/den,5),flush=True)
    (HERE/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
