"""Known versus uncertain scientific naming conventions and complete pure alternatives."""
from itertools import permutations
from repertoire import np,Path,json,features,frontier,F

def relabel(pi):
    # Physical lab emits pi[a] when the old sensor emitted a.
    idx=np.arange(4096);f=idx>>4
    g=np.zeros_like(f)
    for s in range(2):
        for a in range(4):
            g|=(f>>(4*s+pi[a])&1)<<(4*s+a)
    return (g<<4)|(idx&15)

def main():
    base,den=features(range(1,5));pi=list(permutations(range(4)))
    matrix=np.concatenate([base[relabel(p)] for p in pi],axis=1)
    # Pareto front on pooled tasks is a sufficient menu for arbitrary correlated
    # uncertainty about horizon, wiring and which service is later requested.
    rows,ids=frontier(matrix)
    known=np.unique(np.concatenate([frontier(base[relabel(p)])[1] for p in pi]))
    print('pooled',len(ids),'known union',len(known),'distinct',len(np.unique(matrix,axis=0)))
    # A reproducible set of pairwise task mixtures looking for an outside compromise.
    outside=None
    for j in range(matrix.shape[1]):
        for k in range(j):
            scores=matrix[:,j]+matrix[:,k];gap=int(scores.max()-scores[known].max())
            if gap and (outside is None or gap>outside[0]):outside=(gap,j,k,int(scores.argmax()))
    print('witness',outside)
    Path('frames.json').write_text(json.dumps(dict(known=known.tolist(),pooled=ids.tolist(),witness=outside,
                    denominator=2*den,permutations=pi),indent=2)+'\n')
if __name__=='__main__':main()
