"""Recipient-owned first-service access with downstream information sharing."""
import json
from fractions import Fraction as F
from pathlib import Path
from finance import cycles

prior=json.loads((Path(__file__).resolve().parent.parent/'cycle-058/renewal.json').read_text())
v=prior['delay']['1']['values']
pilot=F(str(v['no early route'][0]))
operator=F(str(v['staged shared route'][0]))
informed=F(6)
gain=informed-pilot
reserve=cycles(F(4,5),F(9,4))[0][0]
seed=reserve-F(9,4)
assert seed==1
def row(chance,share):
    # When the second market gets the signal, it pays the first supplier
    # its negotiated share of the incremental operating gain.
    transfer=share*gain
    win=operator+chance*transfer
    lose=pilot+chance*(gain-transfer)
    fee=win-lose
    return dict(access_probability=str(chance),seller_share=str(share),win=str(win),
                lose=str(lose),increment=str(fee),seed_strict=fee>seed)

if __name__=='__main__':
    rows=[row(p,t) for p,t in ((0,0),(F(1,8),0),(F(1,4),0),(1,0),(1,F(1,2)),(1,1))]
    pmax=(operator-pilot-seed)/gain
    assert pmax==F(4,17)
    print(json.dumps(dict(reserve=str(reserve),seed=str(seed),strict_spillover_boundary=str(pmax),
                          pooled_surplus=str(operator+informed-2*pilot),rows=rows),indent=2))
