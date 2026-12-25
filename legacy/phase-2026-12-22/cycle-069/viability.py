"""Exact safety game for two stock types after the old supply is disconnected."""
from itertools import product
import json
def next_stocks(a,b,d,m,yields,crew=1,split=False):
    a-=d;b-=m-d
    if min(a,b)<0:return set()
    reached={(a,b)}
    for _ in range(crew):
        updated=set(reached)
        for x,y in reached:
            if y:updated.add((x+yields[0],y-1))
            if x:updated.add((x-1,y+yields[1]))
            if split:
                # Stronger press: an A or B charge seeds any mix of m+1 new charges.
                for i in range(m+2):
                    if x:updated.add((x-1+i,y+m+1-i))
                    if y:updated.add((x+i,y-1+m+1-i))
        reached=updated
    return reached
def kernel(m,limit,demands,split=False):
    states={(a,b) for a in range(limit+1) for b in range(limit+1-a)}
    safe=states
    while True:
        new={s for s in safe if all(next_stocks(*s,d,m,(m+1,m+1),split=split)&safe for d in demands)}
        if new==safe:return safe
        safe=new
def main():
    rows=[]
    for m in range(1,8):
        cap=3*m+3
        safe=kernel(m,cap,range(m+1))
        expected={(a,b) for a in range(cap+1) for b in range(cap+1-a)
                  if min(a,b)>=m and a+b>=3*m+1}
        assert safe==expected
        rows.append(dict(calls=m,minimum=min(a+b for a,b in safe),verified_limit=cap))
    fixed=kernel(2,8,[1]);split=kernel(2,8,range(3),True)
    return dict(sweep=rows,balanced_four=[s for s in sorted(fixed) if sum(s)==4],
                flexible_press_min=min(sum(s) for s in split))
if __name__=='__main__':print(json.dumps(main(),indent=2))
