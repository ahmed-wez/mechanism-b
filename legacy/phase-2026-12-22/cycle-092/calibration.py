"""Synthesize a paired calibration with publicly readable fixtures. No type report enters the decoder."""
from fractions import Fraction as F
from itertools import product
import json

def invert(a,b):
    mat=[list(map(F,row))+[F(z)] for row,z in zip(a,b)]
    for i in range(len(a)):
        j=next((j for j in range(i,len(mat)) if mat[j][i]),None)
        if j is None:return None
        mat[i],mat[j]=mat[j],mat[i]
        scale=mat[i][i];mat[i]=[z/scale for z in mat[i]]
        for j in range(len(mat)):
            if j!=i:
                scale=mat[j][i];mat[j]=[s-scale*t for s,t in zip(mat[j],mat[i])]
    return tuple(row[-1] for row in mat)
def synthesize(degree):
    # Need weights that annihilate all nuisance offsets but reproduce the oriented contrast.
    from itertools import combinations
    for n in range(1,degree+4):
        for suffix in product((1,-1),repeat=n-1):
            x=(1,)+suffix
            matrix=[[t**k for t in range(n)] for k in range(degree+1)]+[list(x)]
            if len(matrix)>n:continue
            for cols in combinations(range(n),len(matrix)):
                square=[[row[t] for t in cols] for row in matrix]
                sol=invert(square,[0]*(len(matrix)-1)+[1])
                if sol is not None:
                    w=[F(0)]*n
                    for t,v in zip(cols,sol):w[t]=v
                    return x,tuple(w)
def qualify(degree,x,w):
    total=repairs=abstentions=0
    for types in product((0,1),repeat=2):
        for shift in (1,2):
            for coef in product((-2,0,3),repeat=degree+1):
                for lot in (-4,0,5):
                    contrasts=[]
                    for t,orientation in enumerate(x):
                        first,second=types if orientation==1 else types[::-1]
                        common=lot+2*t*t
                        port=sum(c*t**k for k,c in enumerate(coef))
                        left=common+first*shift;right=common+second*shift+port
                        contrasts.append(right-left)
                    signed=sum(a*b for a,b in zip(contrasts,w))
                    assert signed==(types[1]-types[0])*shift
                    estimate=abs(signed)
                    assert estimate==abs(types[0]-types[1])*shift
                    for fresh_load in (-8,0,13):
                        total+=1
                        if estimate:
                            assert fresh_load+shift-estimate==fresh_load
                            repairs+=1
                        else:abstentions+=1
    return dict(world_jobs=total,correct_fresh_repairs=repairs,abstentions=abstentions)
def run():
    rows=[]
    for d in (-1,0,1):
        x,w=synthesize(d)
        rows.append(dict(degree=d,orientation=x,weights=list(map(str,w)),**qualify(d,x,w)))
    # Replay old fixed-bias rule when the second port drifts by two between exposures.
    x,w=synthesize(0)
    seq=[t*2 for t in range(len(x))]
    faulty=abs(sum(a*b for a,b in zip(seq,w)))
    assert faulty==1
    return dict(assays=rows,obsolete_false_mixed=str(faulty))
if __name__=='__main__':print(json.dumps(run(),indent=2))
