"""Select real order books and preannouncements, respecting the information at dispatch."""
from fractions import Fraction as F
from itertools import product,combinations
from functools import lru_cache
from pathlib import Path
import sys,json
prior=Path(__file__).resolve().parent.parent/'cycle-071'
sys.path.insert(0,str(prior))
from qualification import moves
depth=json.loads((prior/'duration-method.json').read_text())['depth']
words=tuple(product(range(2),repeat=depth))
@lru_cache(None)
def service(a,b,book):
    if not book[0]:return F(1)
    total=F(0)
    for d in range(2):
        tails=tuple(w[1:] for w in book if w[0]==d)
        if tails:total+=len(tails)*max((service(*s,tails) for s in moves(a,b,d)),default=F(0))
    return total/len(book)
def word(w):return ''.join('AB'[i] for i in w)
def run():
    states=((1,1),(1,2),(2,1),(0,6),(6,0))
    books=[s for n in range(1,9) for s in combinations(words,n)]
    def separates(book):return all(service(*s,book)<1 for s in states)
    minimal=[b for b in books if separates(b) and not any(separates(b[:i]+b[i+1:]) for i in range(len(b)) if len(b)>1)]
    partitions=[]
    for n in range(1,8):
        for left in combinations(words,n):
            if words[0] not in left:continue
            right=tuple(w for w in words if w not in left)
            if all(service(*s,book)==1 for book in (left,right) for s in ((1,2),(2,1))):
                partitions.append(tuple(map(word,left)))
    return dict(one_seed_per_type=str(service(1,1,words)),full=str(service(1,2,words)),
                clairvoyant=str(sum(service(1,2,(w,)) for w in words)/8),
                minimal=[list(map(word,b)) for b in minimal],perfect_binary_signals=partitions)
if __name__=='__main__':print(json.dumps(run(),indent=2))
