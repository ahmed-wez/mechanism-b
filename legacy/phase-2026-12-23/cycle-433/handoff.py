"""Exact transfer and on-line investigation on the T2-432 apparatus."""
from functools import cache
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-431'))
from pilot import Bench, commission

HORIZON=60
WORLDS=range(64)


@cache
def service(time, state, mask, protective):
    if not time:
        return 0,None
    options=[(0,None)]
    for jump in (1,4):
        dest=(state+jump)%6
        if jump==4 and not mask & (1<<state):
            continue
        if protective and dest%2:
            continue
        value=(jump==4)+service(time-1,dest,mask,protective)[0]
        options.append((value,jump))
    return max(options,key=lambda entry:entry[0])


def certify(private):
    protective=not private
    values=[service(HORIZON,0,m,protective)[0] for m in WORLDS]
    essential=[m for m in WORLDS if all(values[m]>values[m^(1<<i)]
               for i in range(6) if m & (1<<i))]
    offered=np.array([[values[m] if m&w==m else -10000 for w in WORLDS] for m in WORLDS])
    # The zero world forces a no-permission program. Nonessential masks are dominated.
    books={}
    for size in (1,2,4):
        candidates=combinations(essential[1:], min(size-1,len(essential)-1))
        score,book=max((int(offered[[0,*extra]].max(axis=0).sum()),(0,*extra))
                       for extra in candidates)
        books[size]=list(book)
        print('messages',size,'law-summed gain',score,'book',book)
    assert np.array_equal(offered[essential].max(axis=0),values)
    books['full']=essential
    print('full masks',essential,'law-summed gain',sum(values))
    return books


@cache
def investigate(time,state,unknown,enabled,errors):
    # Return sum of optimal yields across compatible worlds, no floating point.
    n=1<<unknown.bit_count()
    if time==0:
        return 0,None
    bit=1<<state
    advance=(state+1)%6
    long=(state+4)%6
    best=investigate(time-1,advance,unknown,enabled,errors)[0],1
    if enabled & bit:
        value=n+investigate(time-1,long,unknown,enabled,errors)[0]
    elif unknown & bit and errors:
        rest=unknown^bit
        value=(n//2+investigate(time-1,long,rest,enabled|bit,errors)[0]
               +investigate(time-1,advance,rest,enabled,errors-1)[0])
    else:
        return best
    return (value,4) if value>best[0] else best


def replay(books):
    recipe=json.loads(commission(Bench(2,(1,0,0,1,1,0)).probe,False))['pair_method']
    for protective,named in [(False,'private'),(True,'protective')]:
        for limit,book in books[named].items():
            total=gross_harm=0
            for mask in WORLDS:
                bits=[(mask>>s)&1 for s in range(6)]
                board=Bench(mask%6,bits)
                record=json.loads(commission(board.probe,recipe))
                inferred=sum(1<<i for i,j in enumerate(record['transitions']) if (j-i)%6==4)
                packet=max((i for i,m in enumerate(book) if m&inferred==m),
                           key=lambda i:service(HORIZON,0,book[i],protective)[0])
                transferred=book[int(json.loads(json.dumps(packet)))]
                state=0
                for time in range(HORIZON,0,-1):
                    jump=service(time,state,transferred,protective)[1]
                    if jump is None:
                        break
                    q=(state+jump)%6
                    dest=(state+1+3*(q!=(state+1)%6)*bits[state])%6
                    assert dest==q
                    total+=jump==4
                    gross_harm+=dest%2
                    state=dest
            print(named,limit,'replay gain,harm',total,gross_harm)


def online():
    for cap in range(7):
        value=investigate(HORIZON,0,63,0,cap)[0]
        sums=[0,0,0]
        for mask in WORLDS:
            state=enabled=gain=err=harm=0
            unknown=63
            for time in range(HORIZON,0,-1):
                jump=investigate(time,state,unknown,enabled,cap-err)[1]
                bit=1<<state
                actual=4 if jump==4 and mask&bit else 1
                if jump==4 and unknown&bit:
                    unknown^=bit
                    if actual==4:
                        enabled|=bit
                err+=actual!=jump
                gain+=actual==4
                state=(state+actual)%6
                harm+=state%2
            assert err<=cap
            sums=[a+b for a,b in zip(sums,[gain,err,harm])]
        assert sums[0]==value
        print('no advice, mistake cap',cap,'summed gain,mistakes,harm',sums)


if __name__=='__main__':
    books={}
    for private in (False,True):
        name='private' if private else 'protective'
        print(name)
        books[name]=certify(private)
    replay(books)
    online()
