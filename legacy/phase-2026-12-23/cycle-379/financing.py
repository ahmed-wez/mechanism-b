"""Finite-horizon acquisition cost after endogenous failure evidence; one bit is costed separately."""
from renewal import *
def audit(row):
    risk=row['pair'];law=exact_physical_weights();b,s,g=map(F,row['hist']);m=2*g
    R={}
    for name,mode,flag in [('blind','private',False),('warn','cautious',True),('informed_private','nonrefuge_private',False),('informed_safe','informed',False)]:
        R[name]=F(compiler(law,risk,flag,mode,8)['reads'])
    # Ex ante expectations; geometric recurrences avoid enumerating a large stochastic tree.
    horizon=32;families=0.;unwarned=0.;z=der=size=1.
    for _ in range(horizon):
        families+=size;unwarned+=der
        der*=float(m)*z;z=float(b)+float(g)*z*z;size*=float(m)
    totals={k:float(R['warn'])*unwarned+float(R[k])*(families-unwarned) for k in ('informed_safe','informed_private')}
    return dict(pair=risk,supercritical=m>1,reads={k:str(v) for k,v in R.items()},horizon=horizon,
        expected_families=families,expected_flag_slots=unwarned,blind_total=float(R['blind'])*families,
        witness_total=totals)
if __name__=='__main__':
    rows=json.loads((base/'results.json').read_text());print(json.dumps([audit(r) for r in rows],indent=1))
