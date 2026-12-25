"""Stress two transfer assumptions: correlated future values and active safe learning."""
from fractions import Fraction as F
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-087'))
from discovery import value
def run():
    independent=F(531,32768); common=F(1,2)
    critical={name:str((cut-independent)/(common-independent)) for name,cut in [
       ('given_premium',F(9,512)),('any_strictly_profitable_premium',F(1,32))]}
    rows=[]
    for h in (1,8,12,16,32):
        wait=value(h,F(1,2),True,F(1,4))[0]
        informed=(value(h,F(0),True,F(1,4))[0]+value(h,F(1),True,F(1,4))[0])/2
        extra=F(3,4)*(informed-wait)-F(1,4)
        rows.append(dict(horizon=h,wait=str(wait),early_increment=str(extra)))
    return dict(common_shock_fraction=critical,early_read=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
