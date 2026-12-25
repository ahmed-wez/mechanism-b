"""All fixed-length private codes and optimal decoders for four future contrasts."""
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
import json

def main():
    k=4
    rows=[]
    for bits in range(k+1):
        best=k*2**k
        for guesses in combinations(range(2**k),2**bits):
            errors=sum(min((world^guess).bit_count() for guess in guesses) for world in range(2**k))
            if errors<=best:best,book=errors,guesses
        rows.append(dict(bits=bits,best_errors=best,prob_error=str(F(best,k*2**k)),example=book))
    switch=min(F(r['prob_error'])/(k-r['bits']) for r in rows[:-1])
    print(rows,'break even',switch)
    (Path(__file__).parent/'future.json').write_text(json.dumps(dict(rows=rows,break_even=str(switch)),indent=2))
if __name__=='__main__':main()
