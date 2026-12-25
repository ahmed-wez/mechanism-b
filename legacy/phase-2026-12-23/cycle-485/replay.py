"""Replay randomized moment assays and compare precision at equal physical movement."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-431'))
from pilot import Bench

compiled=json.loads((HERE/'results.json').read_text())['observables']
weights=[F(1+(i%7)**2) for i in range(64)]
total=sum(weights)
weights=[p/total for p in weights]
def read(bench,j):
    # At reset calibrate phase using known marker 0. Drive to site j,
    # perform B, then exactly enough A operations to mark the short landing.
    word='a'*j+'b'+'a'*((-(j+1))%6)
    return 1-bench.probe(word)
out={}
for name in ['founder_gap','finite_private_harm','finite_protective_yield','all_founder_optima_harmless']:
    terms={int(m):F(a) for m,a in compiled[name]['terms'].items()}
    constant=terms.pop(0,F(0))
    norm=sum(map(abs,terms.values()))
    first=second=reference_second=truth=cost=queries=F(0)
    for i,p in enumerate(weights):
        board=tuple(map(int,format(i,'06b')))
        value=constant
        for m,a in terms.items():
            prob=abs(a)/norm
            bench=Bench(0,board)
            parity=sum(read(bench,j) for j in range(6) if m&(1<<(5-j)))%2
            sign=(-1)**parity
            value+=a*sign
            z=constant+norm*(1 if a>0 else -1)*sign
            first+=p*prob*z
            second+=p*prob*z*z
            cost+=p*prob*bench.moves
            queries+=p*prob*bench.queries
        truth+=p*value
        reference_second+=p*value*value
    assert first==truth
    # Six targeted switches, each using exactly six movements.
    rel=(second-first*first)*cost/((reference_second-truth*truth)*36)
    out[name]=dict(mean=str(first),reads=str(queries),moves=str(cost),
                   movement_variance_ratio=float(rel))
(HERE/'replay.json').write_text(json.dumps(out,indent=2))
print(out)
