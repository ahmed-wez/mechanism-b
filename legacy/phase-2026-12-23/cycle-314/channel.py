"""Charge for the transmitted decoder and allow competing fixed-size error correction."""
from succession import *
from math import comb
from functools import lru_cache
binary=np.arange(8)
K=np.stack([ch[binary^g] for g in binary])
rep_error=sum(comb(9,i)*flip**i*(1-flip)**(9-i) for i in range(5,10))
R=np.array([[rep_error**int(i^j).bit_count()*(1-rep_error)**(3-int(i^j).bit_count()) for j in binary] for i in binary])
def formats(values,root):
    # All 2^24 writable table contents are allowed. Row zero specifies the intended objective.
    cell=K@values
    any_table=np.full(8,int(np.argmax(cell)));any_table[0]=root
    perm=encode(cell,'permutation',root)
    options=[('table',ch@K[any_table]),('bijective',ch@K[perm]),('repeat',R[root])]
    return options
def best(values,root=None):
    candidates=[(name,p,g) for g in (binary if root is None else [root]) for name,p in formats(values,g)]
    return max(candidates,key=lambda a:round(a[1]@values,12))
def main():
    @lru_cache(None)
    def solve_branch(k,l,y):
        bit=B[Z,k]^B[Z,l];like=models[:,bit==y].sum(1)
        q=(like/like.sum())@models
        now,_=procedures(q,1);late,_=procedures(q,2)
        return like.mean(),physical[bit==y].sum(),now,late
    values=[];rules=[]
    for a in binary:
        options=[]
        for k,l in pairs:
            v=np.zeros((2,8));children=[]
            for y in (0,1):
                f,h,now,late=solve_branch(k,l,y);name,p,g=best(late[:,0,a])
                v+=np.array([f,h])[:,None]*(now[a]+np.tensordot(p,late,axes=1))
                children.append((name,int(g),p.tolist()))
            options.append((v,(k,l),children))
        v,j,children=max(options,key=lambda z:round(z[0][0,a],11))
        values.append(v);rules.append((j,children))
    values=np.array(values);rows=[]
    for g in binary:
        fmt,p,_=best(values[:,0,0],g)
        v=np.tensordot(p,values,axes=1)/14
        rows.append(dict(goal=int(g),fmt=fmt,prob=p.tolist(),fit_P=v[0,0],fit_H=v[0,7],held_P=v[1,0],held_H=v[1,7]))
    out=dict(rows=rows,rules=rules,rep_bit_error=rep_error)
    (D/'channel.json').write_text(json.dumps(out,indent=2)+'\n')
    print('rows',[(r['goal'],r['fmt'],round(r['fit_P'],6),round(r['held_H'],6)) for r in rows])
    print('assays',[r[0] for r in rules], 'noisy intended fidelity',rows[0]['prob'][0],rows[-1]['prob'][7])
if __name__=='__main__':main()
