"""Score every audit option by enumerating actual ordered five-visit decks."""
from pathlib import Path
from itertools import permutations
from fractions import Fraction
import json
here=Path(__file__).resolve().parent
for r in json.loads((here/'results.json').read_text()):
    values={}
    for k,deck in r['deck'].items():
        total=number=0
        for order in permutations(deck,5):
            number+=1
            for cash,renew in order:
                total+=cash
                if not renew:break
        values[k]=Fraction(total,20*number)
        assert abs(float(values[k])-r['scores'][k])<1e-9
    assert [k for k,v in values.items() if v==max(values.values())]==r['ties']
    print(r['seed'],r['selected'],r['equivalent'],r['reopen'])
