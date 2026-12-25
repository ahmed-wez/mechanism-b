"""Independent occupancy checks and attainable private-mission frontier."""
import json
import numpy as np
from scipy.optimize import linprog
from fractions import Fraction as F
from pathlib import Path
from itertools import product
root=Path(__file__).resolve().parent
def game(target,alternatives):
    # Rows are priced private missions, columns are entire executable portfolios.
    # Founder invests proportionally in a mix of missions (no negative stakes).
    d=np.array(target)[:,None]-np.array(alternatives).T
    m,n=d.shape
    pri=linprog([0.]*m+[-1.],A_ub=np.column_stack((-d.T,np.ones(n))),b_ub=np.zeros(n),
                A_eq=[[1.]*m+[0.]],b_eq=[1],bounds=[(0,1)]*m+[(None,None)])
    dual=linprog([0.]*n+[1.],A_ub=np.column_stack((d,-np.ones(m))),b_ub=np.zeros(m),
                 A_eq=[[1.]*n+[0.]],b_eq=[1],bounds=[(0,1)]*n+[(None,None)])
    assert pri.success and dual.success and abs(pri.x[-1]-dual.x[-1])<1e-8
    return {'margin':float(pri.x[-1]),'founder_weights':pri.x[:-1].tolist(),'mix':dual.x[:-1].tolist()}
def main():
    science=json.loads((root/'discovery.json').read_text())
    vals=json.loads((root/'selection.json').read_text())
    observed=json.loads((root/'assortment.json').read_text())
    out={}
    for index,d in enumerate(science):
        h=d['predicted'][0]
        # All attainable omission decisions across four equiprobable ownership draws.
        for label,policies in [('late',[(0,)*4,(1,)*4]),('early',list(product((0,1),repeat=4)))]:
            value=lambda p:sum(F(p[j]*(2-(j<3)*h),4) for j in range(4))
            best=max(map(value,policies))
            code=vals['cash_'+str(label=='late')+'_False']['stages'][index]
            assert best*64==code['extra_fitness']
        # Actual single-period outputs: private production with or without
        # shortcut, and total productive nursery output across all four cells.
        # Crews can opt to operate exactly as H. Both missions measured in output units.
        full=[12-6,48]
        mimic=full[:]; selfish=[12-6+2,48-h]
        out[h]={'divergent_only':game(full,[selfish]),'with_compliant':game(full,[selfish,mimic]),
                'gain_naive_vs_measured':float(F(32)-F(observed[str(h)]['optimal'][0]))}
    # Worst material prefix: every single owned nursery could bear the loss.
    # Even 12-10 is nonnegative, and operating production plus owned base
    # returns cover all expenditures within every single round after setup.
    worst_round_margin=min((12+36+2-h)-(6+3) for h in (5,6,10))
    assert worst_round_margin>0
    out['uniform_lower_bound_on_operating_margin']=worst_round_margin
    (root/'frontier.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
