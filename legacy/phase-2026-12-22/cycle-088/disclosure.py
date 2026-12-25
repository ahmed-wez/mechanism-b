"""Replay T2-087 service and the public pricing decision. All quantities are ex ante."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-087'))
from conveyance import evaluate
LAW={'L':(1,3,0,0),'H':(1,0,0,3),'?':(2,3,0,3)}
def policy(theta,evidence,masking):
    # Randomize a known low case only, if a price-compatible pooled menu is desired.
    if evidence=='H':return [(2,F(1))]
    if evidence=='L' and masking:return [(2,masking),(1,1-masking)]
    return [(1,F(1))]
def game(masking=F(0),observation='cap',renewal=(2,3),measure=True):
    records=defaultdict(lambda:defaultdict(F)); useful=F(0)
    for theta in ('L','H'):
        for e,pe in ([(theta,F(3,4)),('?',F(1,4))] if measure else [('?',F(1))]):
            for cap,pc in policy(theta,e,masking):
                if not pc:continue
                _,_,_,schedule=evaluate((0,cap),away=LAW[e])
                for q,a in product(range(4),repeat=2):
                    l,t=schedule[q,a]
                    for active,pa in [(0,F(1,4)),(1,F(3,4))]:
                        b=active*(1 if theta=='L' else 3); filled=min(b,t)
                        w=pe*pc*pa/32
                        useful+=w*(l+filled)
                        views={'none':(), 'cap':(cap,), 'dispatch':(cap,q,a,t,filled),
                               'raw':(e,cap,q,a,t,filled)}
                        records[views[observation]][theta]+=w
    low,high=renewal
    harm=F(0); seller_gain=F(0)
    for record,masses in records.items():
        h=masses['H']; l=masses['L']
        if high*h>low*(h+l):
            harm+=h*(high-low)
            seller_gain+=high*h-low*(h+l)
    assert sum(sum(m.values()) for m in records.values())==1
    return {k:str(v) for k,v in dict(service=useful,consumer_loss=harm,seller_gain=seller_gain,increment=useful-F(37,32)).items()}
if __name__=='__main__':
    print(json.dumps({f'{prices}/{obs}/{pool}':game(pool,obs,prices) for prices,pool in
           [((2,3),F(0)),((2,3),F(1,2)),((3,4),F(1,3)),((3,4),F(3,8))]
           for obs in ('none','cap','dispatch','raw')},indent=2))
