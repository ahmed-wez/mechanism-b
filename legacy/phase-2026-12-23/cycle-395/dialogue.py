"""Optimal binary dialogue, correct everywhere, minimizing training-weighted bits."""
from functools import cache
from placement import observations,rule
import json

def optimize(weights,receiver,interactive):
    @cache
    def visit(xs,ys):
        if receiver=='candidate':
            terminal=all(len({rule(x,y) for x in xs})==1 for y in ys)
        else:
            terminal=all(len({rule(x,y) for y in ys})==1 for x in xs)
        if terminal:return 0,None
        w=sum(weights.get((x,y),0) for x in xs for y in ys)
        best=None
        for axis,values in enumerate((xs,ys)):
            if not interactive and axis==int(receiver=='candidate'):continue
            for bits in range(1,1<<len(values),2):
                lo=tuple(v for j,v in enumerate(values) if bits>>j&1)
                hi=tuple(v for v in values if v not in lo)
                if not hi:continue
                left=visit(lo,ys) if axis==0 else visit(xs,lo)
                right=visit(hi,ys) if axis==0 else visit(xs,hi)
                if left is None or right is None:continue
                cost=w+left[0]+right[0]
                if best is None or cost<best[0]:best=(cost,(axis,lo,left[1],right[1]))
        return best
    return visit(tuple(range(8)),tuple(range(4)))

def evaluate(tree,receiver,weights):
    total=worst=0
    for x in range(8):
        for y in range(4):
            xs,ys=set(range(8)),set(range(4))
            t=tree
            depth=0
            while t:
                axis,lo,l,r=t
                flag=(x,y)[axis] in lo
                s=(xs,ys)[axis]
                if flag:s.intersection_update(lo)
                else:s.difference_update(lo)
                t=l if flag else r
                depth+=1
            pred={rule(i,y) for i in xs} if receiver=='candidate' else {rule(x,j) for j in ys}
            assert pred=={rule(x,y)}
            total+=weights.get((x,y),0)*depth
            worst=max(worst,depth)
    return total,worst
if __name__=='__main__':
    train=observations('1996-Q3');late=observations('1999')
    rows=[]
    for receiver in ('candidate','anchor'):
        for inter in (False,True):
            cost,tree=optimize(train,receiver,inter)
            assert cost==evaluate(tree,receiver,train)[0]
            bits,worst=evaluate(tree,receiver,late)
            rows.append(dict(receiver=receiver,interactive=inter,train_bits=cost,late_bits=bits,
                             worst=worst,tree=tree))
    print(json.dumps(rows,indent=1))
