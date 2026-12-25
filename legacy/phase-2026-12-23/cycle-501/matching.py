"""Preserve each instruction's full cross-executor performance and paired intent stratum."""
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.sparse import csr_matrix
import numpy as np,json
from audit import source,root,interval
def main():
    scores={};intent={}
    for r in source('compliance_data_3b.csv'):
        i=int(r['ID']);j=r['instruction_type'];e=r['delegate_type']
        if e=='human_median':continue
        scores[i,j,e]=[F(r['impl_sum'])]
        intent[i,j]=F(r['intent_sum'])
    for r in source('execution_error.csv'):
        scores[int(r['id']),r['address'],r['executor']].append(-F(r['mean_absolute_error']))
    bins=defaultdict(list)
    for i in range(1,391):
        bins[intent[i,'human'],intent[i,'bot']].append(i)
    sums=defaultdict(lambda:[0,0])
    for ids in bins.values():
        mat={k:np.zeros((len(ids),len(ids)),dtype=np.int8) for k in ['points','accuracy','any fixed weight']}
        for u,i in enumerate(ids):
            for v,j in enumerate(ids):
                pair=[]
                for e,sgn in [('human_avg',1),('gpt',-1)]:
                    pair.append(tuple(sgn*(a-b) for a,b in zip(scores[i,'human',e],scores[j,'bot',e])))
                for k,col in [('points',0),('accuracy',1)]:
                    mat[k][u,v]=all(p[col]>=0 for p in pair)
                mat['any fixed weight'][u,v]=interval(pair) is not None
        for k,m in mat.items():
            left,right=linear_sum_assignment(1-m)
            bad=int(len(ids)-m[left,right].sum())
            matched=maximum_bipartite_matching(csr_matrix(m),perm_type='column')
            assert bad==int((matched==-1).sum())
            sums[k][0]+=int(len(ids)-m.trace())
            sums[k][1]+=bad
    out=dict(strata=len(bins),failures_observed_and_best_relinked=dict(sums))
    (root/'matching.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':main()
