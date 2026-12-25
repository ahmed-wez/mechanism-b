"""Execute the compact service alternative and verify host placement arithmetic."""
from handoff import *
def compile_table(a):
    tree=a.design();sites=[255]*3;leaves=[0]*4
    def emit(m,v,depth,index):
        _,j,p=tree(m,v,2-depth)
        if j<0:
            n=2**(2-depth);leaves[index*n:(index+1)*n]=[p]*n;return
        sites[(1<<depth)-1+index]=j
        b=1<<j
        for side in range(2):emit(m|b,v|(b if side else 0),depth+1,2*index+side)
    emit(0,0,0,0);blob=bytes(sites+leaves)
    for w in range(256):
        idx=mask=0
        for depth in range(2):
            j=blob[(1<<depth)-1+idx];bit=0 if j==255 else w>>j&1
            if j!=255:mask|=1<<j
            idx=2*idx+bit
        assert (blob[3+idx],mask)==assay(tree,w)
    return blob
def independently_verify(r):
    for k,v in r['options'].items():
        k=int(k)
        for tag in ('fit','target'):
            vals=r[tag+'_values'];s=v[tag];cum=den=0
            for correct,n in enumerate(s['K']):
                if not k:
                    vals2=[vals[int(i<correct)+2*int(j<correct)] for i in range(8) for j in range(8) if i!=j]
                else:
                    vals2=[vals[3] if any(i<correct for i in group) else vals[0] for group in combinations(range(8),k)]
                cum+=n*sum(vals2)/len(vals2);den+=n
            assert abs(cum/den-s['future'])<1e-10
if __name__=='__main__':
    data=json.loads((HERE.parent/'cycle-288/results.json').read_text())
    prior=data['stages'][-1]['log'];logged=json.loads((HERE/'results.json').read_text());out={}
    seen={}
    for r,src in zip(logged,[b for b in data['fresh'] if b['method']=='uniform_completion']):
        independently_verify(r)
        pieces=[bytes.fromhex(h) for h in r['packet']['shards']]
        decoded=[list(p[2*i:2*i+2]) for i in range(18) for p in pieces]
        assert decoded==src['log']
        a,_=science(prior,decoded);policy=compile_table(a).hex()
        out[r['seed']]=policy
        if policy in seen:
            # Ask the child which probability it assigns to each possible world.
            # Exact prediction of the current actuator does not answer this query.
            assert a.archive!=seen[policy]
        seen[policy]=a.archive
    print('unique tables',len(seen),out)
    (HERE/'compiled.json').write_text(json.dumps(out,indent=2)+'\n')
