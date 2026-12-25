"""Learn a portable nonempty assay, then compare with a joint exact planner."""
from science import *
from collections import Counter
laws=('any','single')
def bit(l,k):return int(k>0 if l=='any' else k==1)
def packet():
    # Record 12 output bits from known 0/1/2 standards in both attainable modes,
    # with and without a marked reference input. No OR decoder is hard coded.
    bank=[(k,tuple(bit(l,k+s) for s in (0,1))) for l in laws for k in range(3)]
    def search(ids,remaining):
        ans={bool(bank[i][0]) for i in ids}
        if len(ans)==1:return (0,('end',ans.pop()))
        options=[]
        for s in remaining:
            groups=[[i for i in ids if bank[i][1][s]==v] for v in (0,1)]
            if not all(groups):continue
            children=[search(g,[u for u in remaining if u!=s]) for g in groups]
            if all(children):
                options.append((len(ids)+sum(a for a,t in children),(s,children[0][1],children[1][1])))
        return min(options) if options else None
    return json.loads(json.dumps(search(list(range(6)),[0,1])[1]))
def operate(tree,l,f,m):
    a=0
    while tree[0]!='end':
        tree=tree[1+bit(l,(m&f).bit_count()+tree[0])];a+=1
    return tree[1],a
def label(f,task):
    if task=='alarm':return bool(f)
    # Return which candidate rerouting paths are clear, on a new four-tile fixture.
    return int(not(f&3))+2*int(not(f&12))
def solve_panel(n,task,prior,tail=None,myopic=False,emit=False):
    worlds=[(l,f,weight) for l,weight in zip(laws,prior) if weight for f in targets(n)]
    actions=[(m,s) for m in range(1,1<<n) for s in (0,1)]+[('standard',0)]
    responses=[[bit(l,2) if m=='standard' else bit(l,(m&f).bit_count()+s) for l,f,w in worlds] for m,s in actions]
    full=(1<<len(worlds))-1
    partitions=[sum(1<<i for i,v in enumerate(row) if v) for row in responses]
    choices={}
    @cache
    def first(mask):
        ids=[i for i in range(len(worlds)) if mask>>i&1]
        if len({label(worlds[i][1],task) for i in ids})==1:return 0
        mass=sum(worlds[i][2] for i in ids)
        return mass+min(first(mask&part)+first(mask&~part) for part in set(partitions) if mask&part and mask&~part)
    @cache
    def best(mask):
        ids=[i for i in range(len(worlds)) if mask>>i&1]
        mass=sum(worlds[i][2] for i in ids)
        stop=len({label(worlds[i][1],task) for i in ids})==1
        if stop:
            weights=tuple(sum(worlds[i][2] for i in ids if worlds[i][0]==l) for l in laws)
            choices[mask]=('end',label(worlds[ids[0]][1],task),weights)
            if not tail:return F(0)
        opt=None
        if stop:
            weights=tuple(sum(worlds[i][2] for i in ids if worlds[i][0]==l) for l in laws)
            opt=mass*tail(weights)
        for part in set(partitions):
            l,r=mask&part,mask&~part
            if l and r:
                if myopic and mass+first(l)+first(r)!=first(mask):continue
                v=mass+best(l)+best(r)
                if opt is None or v<opt:
                    opt=v;choices[mask]=(actions[partitions.index(part)],r,l)
        return opt
    value=best(full)/sum(w for _,_,w in worlds)
    def serialize(m):
        op,l,r=choices[m]
        return (op,l,r) if op=='end' else (op,serialize(l),serialize(r))
    return (value,serialize(full)) if emit else value
def main():
    image=packet();spent=Counter()
    for l in laws:
        for f in targets(4):
            result=0
            for m,j in [(3,1),(12,2)]:
                occupied,cost=operate(image,l,f,m)
                result+=j*int(not occupied);spent[l]+=cost
            assert result==label(f,'route')
    @cache
    def later(prior):return solve_panel(4,'route',prior)
    separate=solve_panel(3,'alarm',(1,1))+later((1,1))
    joint,parent=solve_panel(3,'alarm',(1,1),later,emit=True)
    inherited=solve_panel(3,'alarm',(1,1),later,myopic=True)
    def play(tree,l,f):
        count=0
        while tree[0]!='end':
            m,s=tree[0]
            read=bit(l,2) if m=='standard' else bit(l,(m&f).bit_count()+s)
            tree=tree[1+read];count+=1
        return tree[1],tuple(tree[2]),count
    kids={};count=0;replayed=0
    for l in laws:
        for f in targets(3):
            ans,w,steps=play(parent,l,f)
            assert ans==label(f,'alarm')
            if w not in kids:
                kids[w]=json.loads(json.dumps(solve_panel(4,'route',w,emit=True)[1]))
            for fresh in targets(4):
                route,_,extra=play(kids[w],l,fresh)
                assert route==label(fresh,'route')
                count+=steps+extra;replayed+=1
    assert F(count,replayed)==joint
    cal=1+mean([solve_panel(3,'alarm',p)+later(p) for p in ((1,0),(0,1))])
    return dict(parent=parent,children={str(k):v for k,v in kids.items()},replayed=replayed,myopic_with_transfer=str(inherited),packet=image,route_costs=dict(spent),worlds_per_mode=11,
                blind_route=str(later((1,1))),known_route=[str(later(p)) for p in ((1,0),(0,1))],
                separate_optima=str(separate),joint_optimum=str(joint),forced_calibration=str(cal))
def mean(x):return sum(x,F(0))/len(x)
if __name__=='__main__':print(json.dumps(main(),indent=1))
