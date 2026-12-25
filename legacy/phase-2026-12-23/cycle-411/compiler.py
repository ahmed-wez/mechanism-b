"""Whole-protocol optimization with no third-party dependencies."""
from itertools import product, combinations

worlds = list(product(range(2), repeat=3))
heads = list(product(range(2), repeat=4))

def stats(world, head):
    a,b,y = world
    # Per world there are eight equally weighted requests.
    fidelity = sum(w*(v==t) for w,v,t in zip((3,3,1,1), head, (a,b,a,b)))
    bonus = sum(v==y for v in head[2:])
    return fidelity,bonus

def solve(rate, bonus):
    scores = [[stats(x,h) for h in heads] for x in worlds]
    best = -1
    min_safe, max_safe = 65,-1
    witness = None
    for book in combinations(range(16), rate):
        total = lo = hi = 0
        encoding = []
        for row in scores:
            utilities = [(row[k][0]+bonus*row[k][1],row[k][0],k) for k in book]
            value = max(u[0] for u in utilities)
            ties = [u for u in utilities if u[0]==value]
            total += value
            lo += min(u[1] for u in ties)
            hi += max(u[1] for u in ties)
            encoding.append(max(ties)[2])
        if total > best:
            best,min_safe,max_safe,witness = total,lo,hi,encoding
        elif total == best:
            min_safe,max_safe = min(min_safe,lo),max(max_safe,hi)
    return best,(min_safe,max_safe),witness

if __name__=='__main__':
    for bonus in (0,1,2,3,4,8):
        best, safe, mapping = solve(4,bonus)
        full = sum(max(f+bonus*p for f,p in (stats(x,h) for h in heads)) for x in worlds)
        print(bonus,64+8*bonus,best,safe,full)
