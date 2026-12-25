"""A reversible reference test, independent delivery receipts, and exact transfer checks."""
from fractions import Fraction as F
from itertools import combinations, permutations, product
import json
import sympy as sp

def plate(route, tray, state):
    # Three channels; four units travel to the indicated primary destination. One
    # additional unit travels to a neighboring destination via a separate outlet.
    primary=[0]*3; secondary=[0]*3
    primary[route[tray]]=4
    secondary[(route[tray]+1)%3]=1
    return primary[state],secondary[state]

def equations(route, actions, audit):
    # One unknown expected cash receipt value per observable event, plus a state term.
    design=[]; values=[]; names=[]
    for a,s in product(actions,range(3)):
        primary,secondary=plate(route,a,s)
        key=(a,'primary' if primary else 'secondary' if a in audit and secondary else 'empty')
        if key not in names:names.append(key)
        design.append((key,s));values.append(primary+secondary)
    mat=sp.Matrix([[int(key==n) for n in names]+[-int(s==i) for i in range(3)] for key,s in design])
    return mat,sp.Matrix(values)

def witness(route,actions,audit):
    mat,u=equations(route,actions,audit)
    for v in mat.T.nullspace():
        if (v.T*u)[0]!=0:return list(map(int,v))
    return None

def train(route):
    # Commissioning counts the actual outputs with a test tray at each destination.
    # The same training coupons supply material to each rerun; recover both bins.
    learned=[]
    for a in range(3):
        row=[]
        for s in range(3):
            stock=5;stock-=5
            p,y=plate(route,a,s)
            leftover=5-p-y
            stock+=p+y+leftover
            assert stock==5
            row.append(p+y)
        learned.append(row)
    return learned

def acquire(rows,active):
    # State offsets implied by equal primary receipts. Return exact cycle conflicts.
    adj={s:[] for s in range(3)}
    for a in active:
        x,y=[s for s in range(3) if rows[a][s]!=4]
        delta=rows[a][x]-rows[a][y]
        adj[x].append((y,delta));adj[y].append((x,-delta))
    offset={}
    for root in adj:
        if root in offset:continue
        offset[root]=0;stack=[root]
        while stack:
            x=stack.pop()
            for y,d in adj[x]:
                if y not in offset:offset[y]=offset[x]+d;stack.append(y)
                elif offset[y]!=offset[x]+d:return None
    return [offset[s] for s in range(3)]

def run():
    audit_trials=0;pair_trials=0
    for r in permutations(range(3)):
        rows=train(r)
        for k in range(4):
            for active in combinations(range(3),k):
                off=acquire(rows,active)
                audit=set(range(3))-set(active)
                assert (off is None)==bool(witness(r,range(3),audit))
                audit_trials+=1
        for acts in combinations(range(3),2):
            assert witness(r,acts,set()) is None;pair_trials+=1
    r=(0,1,2)
    bad=witness(r,range(3),set())
    audited=acquire(train(r),(1,2))
    # Exact expected receipts with nonnegative settlements at arbitrary audit rates.
    caps=[]
    for q in (F(1),F(1,4),F(1,12)):
        for audited_set in ((0,), (0,1,2)):
            one=len(audited_set)==1
            c=(1,2,0) if one else (0,0,0)
            cap=max(6,3/q) if one else max(4,1/q)
            for a,s in product(range(3),repeat=2):
                p,y=plate(r,a,s);u=p+y
                if one:
                    full=(5,6,4)[a];fallback=(0,1,2)[a]
                    bonus=3/q if a==0 else 0
                else:full=4;fallback=0;bonus=1/q
                paid=full if p else fallback+(q*bonus if y else 0)
                assert paid==u+c[s] and max(full,fallback+bonus)<=cap
            caps.append(dict(q=str(q),audited=audited_set,minimum_cap=str(cap)))
    return dict(calibrations=audit_trials,pairs=pair_trials,null_witness=bad,
                single_audit_relative_offsets=audited,settlements=caps)
if __name__=='__main__':print(json.dumps(run(),indent=2))
