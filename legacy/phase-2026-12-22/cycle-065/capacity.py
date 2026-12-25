"""Exact finite source coding of a local dispatch decision before the request arrives."""
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
import json

words=range(16)
def distance(x,y):
    return (x^y).bit_count()
def solve(samples,size,human_fee,private_fee):
    # On each request a single indexed decision must be made before new reads arrive.
    # A memory state specifies all four possible binary answers, including a local delegate's.
    best=-1
    best_books=0
    representative=None
    ranges=None
    for book in combinations(words,size):
        value=0
        min_private=max_private=0
        for x in samples:
            candidates=[]
            for y in book:
                good=2-distance(x>>2,y>>2)
                commercial=2-distance(x&3,y&3)
                candidates.append((human_fee*good+private_fee*commercial,commercial))
            winner=max(z for z,_ in candidates)
            counts=[c for z,c in candidates if z==winner]
            value+=winner
            min_private+=min(counts)
            max_private+=max(counts)
        if value>best:
            best=value;best_books=0;representative=book;ranges=(min_private,max_private)
        if value==best:
            best_books+=1
            ranges=(min(ranges[0],min_private),max(ranges[1],max_private))
    return dict(objective=str(F(best,2*len(samples))),private_accuracy=[str(F(i,2*len(samples))) for i in ranges],
                book=representative,optimal_books=best_books)

def threshold():
    # Human-only dispatch is perfect. Empty commercial information gives one correct bit
    # per pair in expectation. The largest gain/loss ratio over ALL assignments can be
    # found by maximizing the linear functional at the putative boundary.
    rows=[]
    for h,c in ((0,1),(1,1),(2,1),(3,1),(4,1)):
        rows.append(dict(h=h,c=c,**solve(words,4,h,c)))
    return rows
if __name__=='__main__':
    independent=threshold()
    correlated=sorted({4*h+h for h in range(4)})
    print(json.dumps(dict(independent=independent,shared_route=solve(correlated,4,3,1),
                         one_cell=solve(words,2,3,1)),indent=2))
