"""Exact trace audit; chronological service and independent Gaussian expected returns."""
from itertools import product
from fractions import Fraction as F
from math import exp,pi,sqrt
from learner import np,train,N,edges,eye,alt,physical_fit,restore,transfer,contexts,step,combinations


def main():
    counts=[]
    for length in range(6):
        found=0
        for actions in product(range(5),repeat=length):
            mass=[F(1)]+[F(0)]*5
            for i in actions:
                mass[i]=mass[i+1]=(mass[i]+mass[i+1])/2
            if mass[-1]:
                found+=1
                assert actions==(0,1,2,3,4) and mass[-1]==F(1,32)
        counts.append(found)
    print('all ordered words incl repeats; detected by length',counts)
    d=np.random.default_rng(501).normal(size=(N,2));d[-1]*=2
    cov=d@d.T+.12*eye
    archive=np.random.default_rng(502).multivariate_normal(np.zeros(N),cov,32)
    model,_,base=train(archive);base=np.round(base,12)
    choice=min(combinations(range(5),2),key=lambda c:np.trace(model-physical_fit(model,c)@edges[list(c)]@model))
    for name,law,seed in [('familiar',cov,9381),('rotated',np.roll(cov,2,axis=(0,1)),9382)]:
        thetas=np.random.default_rng(seed).multivariate_normal(np.zeros(N),law,512)
        for label,seq in [('information design',list(choice)+[i for i in range(5) if i not in choice]),
                          ('distinguishing design',list(range(5)))]:
            b=base+eye[0]; outputs=[]
            for k in range(5):
                i=seq[k]
                outputs.append(thetas@edges[i]);b=step(b,i,edges[i]@base)
                M=physical_fit(model,seq[:k+1])
                score=(np.stack(outputs,axis=1)@M.T)@contexts.T
                changes=np.sum((score+b[-1]*contexts[:,-1]>=0)!=(score+base[-1]*contexts[:,-1]>=0))
                if k==4: print(name,label,'chronological final service changes',changes)
        A=physical_fit(model,range(5))@edges
        for weight in [1.2,0.]:
            values=[]
            for x in contexts:
                z=x@A
                sigma=sqrt(z@law@z)
                values.append(sqrt(2/pi)*(x@law@z)/sigma*exp(-weight**2/(2*sigma**2)))
            print(name,'weight',weight,'population founder return',np.mean(values))
    revised=base-2.4*(eye[4]+eye[5])
    rec=restore(transfer(base,edges@revised))
    assert np.allclose(rec,revised)
    invisible=base+2.4*alt
    assert np.allclose(edges@invisible,edges@base)
    print('revised weights, grounded change and invisible change',rec[-1],invisible[-1])
    # Representation change: rotate the parameter and all covectors, including the archive anchor.
    rot=np.linalg.qr(np.random.default_rng(9383).normal(size=(N,N)))[0]
    b=base+eye[0]; moved=rot@b
    for i in list(range(5))*12:
        z=rot@edges[i]
        moved+=z*((edges[i]@base-z@moved)/(z@z))
        b=step(b,i,edges[i]@base)
        assert np.allclose(moved,rot@b)
    print('rotated implementation matched across 60 updates')


if __name__=='__main__':
    main()
