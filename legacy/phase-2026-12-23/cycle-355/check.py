"""Independent exhaustive feasibility check for all adaptive depth-two query trees."""
import itertools,json
r=json.load(open('results.json'))
for double in (False,True):
    values=[]
    for moved,mandate,flip in itertools.product(range(2),repeat=3):
        protected={mandate,2}
        route=list(range(5))
        if moved:
            route[:2]=[1,0]
            if double:route[2:4]=[3,2]
        decision=tuple(i for i,x in enumerate(route) if x in protected)
        answers=[int(i!=x) for i,x in enumerate(route)]
        answers.extend(int(i in protected)!=flip for i in range(5))
        answers.extend(int(i in decision)!=flip for i in range(5))
        values.append((answers,decision))
    count=0
    for root,left,right in itertools.product(range(15),repeat=3):
        seen={}
        for bits,target in values:
            first=bits[root]
            leaf=first,bits[right if first else left]
            if leaf in seen and seen[leaf]!=target:break
            seen[leaf]=target
        else:count+=1
    assert bool(count)!=double
    print('Second swap allowed:',double,'perfect depth-two trees:',count,'of 3375')
for row in json.load(open('robust.json'))['bayes3']['cases']:
    good,bad,n,net=row
    assert n==3 and good-8*bad-n==net
