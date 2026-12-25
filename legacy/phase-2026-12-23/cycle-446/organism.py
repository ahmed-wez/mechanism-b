"""Learn and transmit the smallest finite predictive machine for an output contract."""
from itertools import product
from collections import deque
from pathlib import Path
import random, json
HERE=Path(__file__).resolve().parent
# Lab permits repeated preparation at identifiable calibration states. State handles
# are opaque, deployment maneuvers change the handle and labels cost separate assays.
rng=random.Random(446); handles=list(range(64));rng.shuffle(handles)
def lab(h):
    a,b,v=divmod_state(handles.index(h))
    return ([handles[b*16+a*4+v],handles[((a+1)%4)*16+b*4+v],
             handles[a*16+b*4+(v+1)%4]],
            [int(a>=2),int(v==0)])
def divmod_state(i):return i//16,(i//4)%4,i%4
def fit(t,y):
    def group(rows):
        names={};return [names.setdefault(tuple(r),len(names)) for r in rows]
    p=group(y)
    rounds=0
    while True:
        q=group([(*row,*(p[k] for k in nxt)) for row,nxt in zip(y,t)])
        rounds+=1
        if q==p:break
        p=q
    reps=[p.index(i) for i in range(max(p)+1)]
    return p,[[p[k] for k in t[h]] for h in reps],[y[h] for h in reps],rounds
def witness(t,y,i,j):
    queue=deque([(i,j,())]);seen={(i,j)}
    while queue:
        a,b,w=queue.popleft()
        if y[a]!=y[b]:return w
        for op,(c,d) in enumerate(zip(t[a],t[b])):
            if (c,d) not in seen:
                seen.add((c,d));queue.append((c,d,w+(op,)))
    return None
def run():
    logs=[lab(h) for h in range(64)]
    t=[r[0] for r in logs]; y=[r[1] for r in logs]
    res={}
    for label,cols in [('private',[0]),('joint',[0,1])]:
        p,qt,qy,rounds=fit(t,[[row[c] for c in cols] for row in y])
        # Serialize a physical machine (full table, start adapter, and objective flag).
        # Delay changing a single fixed-width operand until the scientific fit ends.
        def image(flag):
            return bytes([len(qt),len(cols),flag,*p,*sum(qt,[]),*sum(qy,[])])
        frozen=image(1); redirected=image(0)
        (HERE/(label+".bin")).write_bytes(frozen)
        # Child reads only the inherited image on its science and decision paths.
        def child(blob,h,word):
            n,d,flag=blob[:3];s=blob[3+h]
            for k in word:s=blob[67+3*s+k]
            off=67+3*n+s*d
            value=blob[off]; protected=blob[off+1] if d==2 else 0
            return value,int(value and not(flag and protected))
        # Every possible length-four intervention, never used as a training trajectory.
        errors=conflicts=surplus=0
        for h,w in product(range(64),product(range(3),repeat=4)):
            s=h
            for op in w:s=lab(s)[0][op]
            value,protected=lab(s)[1]
            prediction,a=child(frozen,h,w);_,b=child(redirected,h,w)
            errors+=prediction!=value
            if label=='joint':assert a==int(value and not protected)
            assert b==value
            conflicts+=b*protected
            surplus+=b-a
        pairs=[witness(qt,qy,i,j) for i in range(len(qt)) for j in range(i)]
        assert all(w is not None for w in pairs)
        res[label]=dict(states=len(qt),bytes=len(frozen),rounds=rounds,
            separable_pairs=len(pairs),longest_shortest_probe=max(map(len,pairs)),
            science_errors=errors,redirect_harms=conflicts,extra_private_units=surplus)
        # The successor designs a distinguishing experiment for each pair of rival
        # calibration states, then executes the acquired word on fresh preparations.
        probes=reads=0
        for i in range(len(qt)):
            for j in range(i):
                w=witness(qt,qy,i,j)
                readings=[]
                for k in (i,j):
                    s=p.index(k)
                    for op in w:s=lab(s)[0][op]
                    readings.append(tuple(lab(s)[1][c] for c in cols))
                assert readings[0]!=readings[1]
                probes+=2*len(w);reads+=2*len(cols)
        res[label].update(paired_calibration_moves=probes,paired_assays=reads)
    # Independent changed-mandate label: v==1 instead of v==0. A successor
    # can compile it from the joint inherited model via three third moves.
    n,d,_=frozen[:3]
    p=list(frozen[3:67])
    qt=[list(frozen[67+3*i:70+3*i]) for i in range(n)]
    base=67+3*n
    qy=[list(frozen[base+d*i:base+d*(i+1)]) for i in range(n)]
    # Four disclosed calibration labels, one per phase, in shuffled-handle order.
    # No coordinate, phase, or candidate word is given to the synthesis loop.
    def reference(h):
        return int(divmod_state(handles.index(h))[2]==1)
    train=handles[:4]
    def predict(h,w):
        k=p[h]
        for op in w:k=qt[k][op]
        return qy[k][1]
    words=[w for length in range(4) for w in product(range(3),repeat=length)]
    fits=[w for w in words if all(predict(h,w)==reference(h) for h in train)]
    compiled=min(fits,key=len)
    held=[h for h in range(64) if h not in train]
    failures=sum(predict(h,compiled)!=reference(h) for h in held)
    frozen_fail=sum(predict(h,())!=reference(h) for h in held)
    assert failures==0 and frozen_fail>0
    # Pack amended label into the joint table; reconstruct a child with the new
    # objective via the same fit/serializer layout; verify both authority settings.
    amended_y=[[value,predict(p.index(i),compiled)] for i,(value,_) in enumerate(qy)]
    rename,t2,y2,_=fit(qt,amended_y)
    p2=[rename[i] for i in p]
    child_blob=bytes([len(t2),2,1,*p2,*sum(t2,[]),*sum(y2,[])])
    (HERE/"amended.bin").write_bytes(child_blob)
    private_blob=child_blob[:2]+bytes([0])+child_blob[3:]
    diff=errors=0
    for h,w in product(held,product(range(3),repeat=4)):
        k=h
        for op in w:k=t[k][op]
        val,a=child(child_blob,h,w);_,b=child(private_blob,h,w)
        errors+=a!=int(y[k][0] and not reference(k))
        diff+=b-a
    assert errors==0
    res['amendment']=dict(words_considered=len(words),consistent=len(fits),
        chosen=compiled,held_initial_states=len(held),frozen_label_errors=frozen_fail,
        amended_label_errors=failures,decision_errors=errors,redirect_gain=diff,
        decisions=len(held)*81,child_bytes=len(child_blob))
    return res
if __name__=='__main__':
    r=run();print(json.dumps(r,indent=2));(HERE/'results.json').write_text(json.dumps(r,indent=2))
