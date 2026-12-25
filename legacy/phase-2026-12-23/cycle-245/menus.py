"""Finite reconstructions from Erlei et al. Table 4 and section 4.1."""
import json
from itertools import product
from math import sqrt, comb
from fractions import Fraction

def triples(n):
    for a in range(n+1):
        for b in range(n-a+1):
            yield (a,b,n-a-b)

def earnings(hist):
    accepted=0
    rows=[]
    for j,count in enumerate(hist):
        accepted+=count
        offer=100*j
        rows.append(((500-offer)*accepted,offer*accepted))
    return rows

def omission(hist):
    total=[0,0]
    selected=[]
    for i,count in enumerate(hist):
        if not count: continue
        sample=list(hist)
        sample[i]-=1
        scores=earnings(sample)
        j=max(range(6),key=lambda j:scores[j][0])
        selected.append([100*i,100*j,count])
        if j>=i:
            total[0]+=count*(500-100*j)
            total[1]+=count*100*j
    return dict(earnings=total,selection=selected)

def reconstruct():
    out=[]
    for low,high in product(triples(22),triples(14)):
        h=low+high
        mean=sum(i*100*n for i,n in enumerate(h))/36
        if not 227.5<=mean<228.5:continue
        ss=sum(n*(100*i-mean)**2 for i,n in enumerate(h))
        for denominator in (35,36):
            if 84.85<=sqrt(ss/denominator)<84.95:
                out.append(dict(hist=h,denominator=denominator,rows=earnings(h),loo=omission(h)))
    return out

def voter_bounds():
    labels=['person','assisted','autonomous']
    top=dict(zip(labels,[142,111,36]))
    bounds={}
    for i,a in enumerate(labels):
        for b in labels[i+1:]:
            bounds[a+' over '+b]=[top[a],289-top[b]]
    # Independent joint witnesses: each first-choice group puts A second
    # or last when A is not already first.
    profiles=[]
    for second in (True,False):
        rankings=[]
        for first,n in top.items():
            rest=[v for v in labels if v!=first]
            rest.sort(key=lambda v:(v!='autonomous') if second else (v=='autonomous'))
            rankings.append(([first]+rest,n))
        profiles.append({r:sum(n for rank,n in rankings if rank.index('autonomous')<rank.index(r))
                         for r in labels[:2]})
    return dict(bounds=bounds,autonomous_witnesses=profiles)

if __name__=='__main__':
    fits=reconstruct()
    compatible=[row for row in fits if row['hist'][5]>0]
    assert len(compatible)==1
    h=compatible[0]['hist']
    expanded=[i*100 for i,n in enumerate(h) for _ in range(n)]
    direct=[sum((500-offer) for v in expanded if v<=offer) for offer in range(0,501,100)]
    assert direct==[row[0] for row in earnings(h)]
    # Conditional on threshold <=300, the gain per anchor is positive at 300
    # and negative at <=200. Positive expected gain requires p(300 | <=300)>1/3.
    n=sum(h[:4]); hits=h[3]
    tail=sum(Fraction(comb(n,j)*2**(n-j),3**n) for j in range(hits,n+1))
    print(json.dumps(dict(reconstructions=fits,figure_compatible=compatible[0],
                          conditional_tail=float(tail),choice=voter_bounds()),indent=2))
