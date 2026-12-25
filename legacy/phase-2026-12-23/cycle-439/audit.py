"""Leafwise replay directly under the three independent raw panel laws."""
from itertools import combinations,product
from fractions import Fraction as F
from allocation import np,json,ROOT,MENUS,WEIGHTS,TABLES,laws,COST,Scientist


def direct(node,menu,t,masks):
    if node[0]=='read':
        _,i,s,lo,hi=node
        acc=np.zeros(4)
        for v,child in enumerate((lo,hi)):
            take=masks.copy()
            take[i]=take[i]&(TABLES[:,s]==v)
            acc+=direct(child,menu,t,take)
        acc[-1]+=np.prod([laws[2]@m for m in masks])
        return acc
    result=np.zeros(4)
    mass=[laws[2]@m for m in masks]
    for i,r in enumerate(MENUS[menu][node[1]]):
        result[r]=np.prod([mass[j] for j in range(3) if j!=i])*(laws[2]@(masks[i]*TABLES[:,t]))
    return result


def value(x,rights,weights):
    return max(sum(x[i]*weights[r] for i,r in enumerate(perm)) for perm in rights)


def gain(x,y,menu,ws):
    return (value(x,menu,ws)+value(y,menu,ws)-value(tuple(a+b for a,b in zip(x,y)),menu,ws))/2


def main():
    rows=json.loads((ROOT/'controllers.json').read_text())
    ar={}
    for row in rows:
        for k,tr in row['trees'].items():
            before=direct(tr,row['menu'],row['t'],[np.ones(256,dtype=bool)]*3)
            assert np.allclose(before,row['eval'][k],atol=1e-12,rtol=0)
            if row['training']=='parent':
                child=Scientist(laws[1],row['t'],row['menu'],k)
                replay=Scientist(laws[2],row['t'],row['menu'],k)
                vals=replay.eval(tr,((),(),()),child)
                ar.setdefault((row['menu'],k),[]).append(vals[:3]@WEIGHTS[k]-COST*vals[-1])
    print('independent archive replays:',len(rows)*2)
    print('parent inquiry with child decoder, test net by own objective',
          {str(k):round(np.mean(v),8) for k,v in ar.items()})
    states=list(product((0,1),repeat=3))
    weights=[tuple(map(int,WEIGHTS[k])) for k in ('P','H')]
    full=MENUS['free']
    for rights in [full,*combinations(full,2)]:
        for x,y in combinations(states,2):
            assert gain(x,y,rights,weights[0])==gain(x,y,rights,weights[1])
    cases=[]
    for x,y in combinations(states,2):
        gains=[gain(x,y,MENUS['triangle'],w) for w in weights]
        if min(gains)==0 and max(gains)>0:cases.append((x,y,gains))
    print('two-world zero-versus-positive witnesses',len(cases))
    for c in cases[:4]:print(c)


if __name__=='__main__':main()
