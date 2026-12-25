"""Local delivery replay with the replacement right held by the original service recipient."""
from pathlib import Path
import sys,json
from fractions import Fraction as F
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-095'))
from replay import read_rows,above

def replay():
    raw=read_rows('oxford');stats={}
    for mode in ('early_independent','late_guarantee','late_wait','shared_resource','stale_order'):
        protected=duplicate=missed=exercised=0
        for scope in (1961,1991):
            for month in range(1,13):
                for diverted in (False,True):
                    expected=above(raw,'rain',2022,month,scope)[0]
                    # A positive receipt means a usable payload is already held by the recipient.
                    early_receipt=not diverted and mode not in ('late_guarantee','late_wait')
                    exercise=not early_receipt and mode!='late_wait'
                    primary=not diverted
                    backup=None
                    if exercise:
                        exercised+=1
                        if not(mode=='shared_resource' and diverted):
                            use=1961 if mode=='stale_order' else scope
                            backup=above(raw,'rain',2022,month,use)[0]
                    # Product here is the authorized binary disposition alone.
                    valid=primary or backup==expected
                    if valid:protected+=1
                    else:missed+=1
                    duplicate+=int(primary and backup is not None)
        stats[mode]=dict(served=protected,unserved=missed,backup_attempts=exercised,duplicates=duplicate)
    return stats
def accounting():
    q=F(9,16);loss=F(1,4);fixed=F(1,50);strike=F(1,16)
    reliable=fixed+q*strike
    return dict(no_protection=str(q*loss),early_right=str(reliable),
                guaranteed_without_early_evidence=str(fixed+strike),
                break_even_guaranteed_spot_price=str(strike+fixed/q),
                no_action_state_backup_expense=str((1-q)*strike),
                maximum_cash=str(fixed+strike))
if __name__=='__main__':print(json.dumps(dict(delivery=replay(),finance=accounting()),indent=2))
