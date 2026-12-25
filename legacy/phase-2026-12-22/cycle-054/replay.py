"""Replay a precommitted menu from its observable selections, and break the commitment."""
import json
from fractions import Fraction as F
from itertools import product
from pathlib import Path

root=Path(__file__).resolve().parent
menu=json.loads((root/'offers.json').read_text())['risk=1/2 gain=8 strict']['offers']
tasks=list(product((F(0),F(1,4),F(3,4),F(1)),(F(1),F(3))))

def trial(change):
    errors=missed=withdrawn=0
    for r,L in product(('C','S'),(4,8,12)):
        def value(offer):
            move=offer['role']=='C'
            prob=int(move) if change else F(offer['assignment'])
            return (F(offer['pay'])+F(1,48)+L*prob-(4 if move else 2*(r=='C'))-F(1,4))
        best=max(menu,key=value)
        if value(best)<F(L,2):
            withdrawn+=1
            continue
        # The successor sees the selected action, never the holder's true role.
        inferred=best['role']
        errors+=inferred!=r
        for risk,wage in tasks:
            truth=wage>=4-risk*4*(r=='C')
            predicted=wage>=4-risk*4*(inferred=='C')
            missed+=predicted!=truth
    return dict(participants=6-withdrawn,role_errors=errors,subsequent_choice_errors=missed,
                forecasts=(6-withdrawn)*len(tasks))
if __name__=='__main__':
    honest,changed=trial(False),trial(True)
    assert honest['role_errors']==honest['subsequent_choice_errors']==0
    print(json.dumps(dict(committed=honest,anticipated_override=changed),indent=2))
