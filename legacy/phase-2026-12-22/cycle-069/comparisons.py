"""Separate finite-horizon private value of information from useful trial output."""
from fractions import Fraction as F
from finance import optimize
import json
def run():
    rows=[]
    for horizon in (8,16):
        known=[optimize(horizon,16,20,known=(h,)) for h in range(2)]
        oracle=sum(F(r['cost']) for r in known)/2
        normal=optimize(horizon,16,20)
        forced=optimize(horizon,16,20,force=True)
        rows.append(dict(shifts=horizon,adaptive=normal['cost'],full_assay=forced['cost'],
                         free_information=str(oracle),free_information_value=str(F(normal['cost'])-oracle),
                         forced_loss=forced['miss']))
    return rows
if __name__=='__main__':print(json.dumps(run(),indent=2))
