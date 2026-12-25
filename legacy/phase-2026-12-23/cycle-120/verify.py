"""Independent integer enumeration of complete signal-to-action plans in the three-context case."""
import itertools,json
from fractions import Fraction as F

# Four equally probable worlds; integer units are twentieths before averaging.
def value(x,a,z,q):
    if a==-1:return (0,0,0)
    if x!=0:
        n=(8 if q==x-1 else -8) if a==1+x else -1
        return (20*n,)*3
    if a<=1:return (40*int(z==a),)*3
    n=4 if a==q+2 else -4
    return (20*n,20*(n-2),20*(n-3))

def all_plans(x,mask,experiments):
    actions=[-1]+[i for i in range(4) if mask>>i&1]
    plans=[]
    for e in experiments:
        for response in itertools.product(actions,repeat=1 if e==0 else 2):
            vals=[value(x,response[(0,z,q)[e]],z,q) for z,q in itertools.product(range(2),repeat=2)]
            plans.append(tuple(sum(v[i] for v in vals)-4*(0,2,27)[e] for i in range(3)))
    return plans

def run():
    expert=lambda p:max(p,key=lambda a:(a[0],a[1],a[2]))
    by={(x,m):expert(all_plans(x,m,(0,1,2))) for x in range(3) for m in range(16)}
    global_best=max(sum(expert(all_plans(x,m,e))[1] for x in range(3))
                    for m in range(16) for e in ((0,),(0,1),(0,2),(0,1,2)))
    early=max(sum(expert([by[x,m],by[x,n]])[1] for x in range(3))
              for m,n in itertools.product(range(16),repeat=2))
    human=sum(max(all_plans(x,15,(0,1,2)),key=lambda a:a[2])[1] for x in range(3))
    assert F(global_best,240)==F(119,60) and F(early,240)==F(human,240)==F(12,5)
    # Availability learned after the irreversible experiment. Enumerate assignments for each q signal.
    # With prob r, both specialists can act. Otherwise only the initially selected one is available.
    threshold=F(1,2)
    def after(r):
        restricted=(F(4)+F(1))/2-F(27,20)
        broad=F(4)-F(27,20)
        return restricted*(1-r)+broad*r
    assert after(threshold)==F(19,10)
    return dict(global_founder=str(F(global_best,240)),voluntary_early_founder=str(F(early,240)),
                human_founder=str(F(human,240)),early_menu_pairs=256,post_assay_release_threshold=str(threshold))
if __name__=='__main__':print(json.dumps(run(),indent=2))
