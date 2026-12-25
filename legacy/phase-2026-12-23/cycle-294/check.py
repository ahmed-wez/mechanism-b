"""Count surviving host placements directly instead of using a Hamming-loss utility."""
from placement import *
data=json.loads((HERE/'results.json').read_text());wt=exact_physical_weights().tolist()
counts={}
for stage in data:
    for mode,rows in stage['data'].items():
        for r in rows:
            total=failed=errors=0
            for w,n in enumerate(wt):
                if n==0:continue
                m=v=0
                while True:
                    i,acts=r['route'][f'{m},{v}']
                    if i==-1:break
                    b=1<<i;assert not b&m
                    m|=b;v=w&m
                assert m.bit_count()<=2
                for j,act in enumerate(acts):
                    wrong=set(i for i in sites if ((act>>i)&1)!=(((w>>i)^(w>>j))&1))
                    placements=([r['roles']] if mode.endswith('known') else combinations(sites,1 if mode.startswith('one') else 2))
                    for hosts in placements:
                        total+=n;errors+=n*len(wrong)
                        failed+=n*int(all(h in wrong for h in hosts))
            assert abs(1-failed/total-r['target']['survival'])<1e-12 and abs(errors/total-r['target']['errors'])<1e-12
            if mode=='two_known':assert failed==0
    print('placement replay passed',stage['n'],sum(map(len,stage['data'].values())))
