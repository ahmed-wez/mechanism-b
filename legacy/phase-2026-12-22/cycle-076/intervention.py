"""Execute counterfactual order and dispatch operations using the previous beneficiary register."""
from fractions import Fraction as F
from pathlib import Path
from itertools import product
import tempfile,sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-075'))
from fulfillment import endpoint,submit
from demand import WORLD,H
from discovery import acquire
def weight(w):return F(w[3],54)
def run(root):
    rows=[]
    for public,available,overflow in product((False,True),repeat=3):
        db=endpoint(root/f'{public}-{available}-{overflow}.db')
        n=delivered=errors=extra=F(0)
        for key,w in enumerate(WORLD):
            h,k,bins,mult=w;p=weight(w)
            pair,_=acquire(H[h])
            # Ask after seeing the first bin, before exhausting the two reserved reads.
            order=not public and bins[0]==1
            if order:
                with db:db.execute('insert into request values(?,?)',(key,'routing consultation'))
                n+=p
            if order and available:
                submit(db,'order','desk',key,'routing consultation')
                delivered+=p
            if public or order and available:
                guess=bins[pair[0]]+bins[pair[1]]
            elif max(bins[:2])>1:guess=4
            elif overflow:
                extra+=p
                guess=2 if bins[2]==1 else 4
            else:guess=2
            # Lane sized for 2*k items. Verify actual fit independently of the invoice.
            errors+=p*(2*guess!=sum(bins))
        assert db.execute('select count(*) from delivered').fetchone()[0]<=len(WORLD)
        db.close()
        rows.append(dict(early_lesson=public,requested_service_available=available,overflow=overflow,
                         requested=n,fulfilled=delivered,error=errors,extra_reads=extra))
    return rows
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as d:print(json.dumps(run(Path(d)),indent=2,default=str))
