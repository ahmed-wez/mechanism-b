"""Falsify substitution of an after-release random booking for known alternate revenue."""
from fractions import Fraction as F
import json
from settlement import terms,R
from noise import C,V

def run():
    missed=[]
    for j,c in enumerate(C):
        prob=F(7-j,7)
        assert R*(1-prob)==c
        for i,v in enumerate(V):
            offer=(1-prob)*terms(v,F(0))+prob*(R+terms(v,R))
            if v>c and offer<R:
                missed.append([i,j,str(offer)])
    assert missed
    return dict(strictly_declined_valuable_trades=len(missed),first=missed[0],
                expected_cost_preserved=True)
if __name__=='__main__':print(json.dumps(run(),indent=2))
