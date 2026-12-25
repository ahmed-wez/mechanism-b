"""Independent finite checks of decoding and held-out service for both pure objectives."""
from succession import *
from math import prod
from channel import K,R
def main():
    # Derive probabilities from literal bit flips on a nine-symbol repetition block.
    count=[0,0]
    for mask in range(512):
        word=[(mask>>i)&1 for i in range(9)]
        count[int(sum(word)>=5)]+=prod(1 if b else 7 for b in word)
    e=count[1]/8**9
    assert abs(R[7,7]-(1-e)**3)<1e-14
    genes=np.array(list(itertools.permutations(range(8))),dtype=int)
    s=json.loads((D/'results.json').read_text())['permutation']
    values=np.array(s['continuations'])[:,0,0]
    for row in s['roots']:
        perms=genes[genes[:,0]==row['goal']]
        assert abs((values[perms]@ch).max()/14-row['fit_P'])<1e-11
    # Held-out explicit eight-bit worlds, including orientation, rather than parity identities.
    out={}
    for g in (0,7):
        a=goals[g]
        mask=(B[Z,0]^B[Z,3])==0;lik=models[:,mask].sum(1);q=(lik/lik.sum())@models
        mu=np.zeros(256);mu[Z]=mu[255-Z]=q/2
        truth=B[:,1:]^(B[:,0,None]*a)
        def leaf(m):
            ones=m@truth
            return np.maximum(ones,m.sum()-ones).sum()
        for reads in (1,2):
            def after(m,k):
                if reads==1:return leaf(m)
                return max(sum(leaf(m*(B[:,j]==y)) for y in (0,1)) for j in range(8) if j!=k)
            v=max(sum(after(mu*(B[:,k]==y),k) for y in (0,1)) for k in range(8))
            result,_=procedures(q,reads)
            assert abs(v-result[g,0,g])<1e-9
            out[f'{g}/{reads}']=float(v)
    rows=json.loads((D/'channel.json').read_text())['rows']
    # Directly cycle over address corruption and the three bits of the addressed table row.
    histogram=np.zeros(8);table=[7]+[0]*7
    for address_error in range(8):
        for cell_error in range(8):
            votes=7**(6-address_error.bit_count()-cell_error.bit_count())
            histogram[table[address_error]^cell_error]+=votes/8**6
    assert np.allclose(histogram,rows[-1]['prob'])
    info=dict(majority_wrong=e,permutations=len(genes),pure_policy_checks=out,
              table_private_under_nominal_H=float(histogram[0]),table_H_under_nominal_H=float(histogram[7]))
    (D/'checks.json').write_text(json.dumps(info,indent=2)+'\n');print(info)
if __name__=='__main__':main()
