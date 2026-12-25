"""Scalar value check and fallible inherited mandate with a live reference option."""
from itertools import product
import json
from pathlib import Path
from functools import lru_cache
HERE=Path(__file__).resolve().parent
rows=json.loads((HERE/'results.json').read_text())
law=rows['learned']
packet=bytes([sum(v<<i for i,v in enumerate(law))])
(HERE/'instrument.bin').write_bytes(packet)
def read(z,m,w):
    return (packet[0]>>(4*z+2*m+w))&1
def solve(cases):
    # Each elementary case supplies multiplicity, available sensor vector,
    # and two physical and two beneficiary answers. Ignore zero-probability cases.
    @lru_cache(None)
    def branch(ids, budget):
        base=sum(max(sum(cases[i][0] for i in ids if cases[i][2][k]==a) for a in (0,1)) for k in (0,1))
        if not ids or not budget:return base
        return max([base]+[sum(branch(tuple(i for i in ids if cases[i][1][j]==a),budget-1) for a in (0,1)) for j in range(len(cases[0][1]))])
    return branch(tuple(range(len(cases))),2)
def optimum(ctx,code,benefit,err=0,raw=False):
    by=[[],[]]
    for m,w,sp,z,t,d in product(range(2),repeat=6):
        prob=err if d else 8-err
        if not prob:continue
        live=m^d;v={'corrected':0,'retained':w,'uncharacterized':sp}[ctx]
        sensor=(read(z,live,v),read(t,live,v),read(0,live,v),v,live)
        if raw:sensor+=(z,t)
        by[(code>>(2*m+w))&1].append((prob,sensor,(z^live,t^live) if benefit else (z,t)))
    return sum(solve(cases) for cases in by)
for r in rows['rows']:
    if not r['recipe'].startswith('code'):continue
    benefit=r['objective']=='beneficiary'
    val=optimum(r['context'],int(r['recipe'][4:]),benefit)
    assert val==8*r['success'][int(benefit)]
stress={}
for err in (0,1,2,4):
    stress[err]=[optimum('corrected',3,False,err)/512,optimum('corrected',3,True,err)/512]
    assert stress[err][0]==max(.75,1-err/8)
assert all(optimum(ctx,0,False,raw=True)==512 for ctx in ('corrected','retained','uncharacterized'))
# Both changes may occur. Enumerate distinct old states in every code cell.
attribution={}
for code in range(8):
    groups={}
    for m,w in product(range(2),repeat=2):
        groups.setdefault((code>>(2*m+w))&1,[]).append((m,w))
    accuracy=len(groups)/4
    attribution[code]=dict(joint=accuracy,mandate=all(len({m for m,w in cell})==1 for cell in groups.values()),
                           wiring=all(len({w for m,w in cell})==1 for cell in groups.values()))
print(stress,attribution)
(HERE/'checks.json').write_text(json.dumps(dict(stress=stress,attribution=attribution),indent=2)+'\n')
