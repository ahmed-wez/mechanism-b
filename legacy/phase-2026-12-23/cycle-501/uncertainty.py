"""Sharp physical contamination bounds; absent labels never become human observations."""
from fractions import Fraction as F
from collections import Counter
from audit import differences,interval,value,root
import json
def required(pair,shared):
    (a,b),(c,d)=pair
    ts={F(0),F(1,2),F(1)}
    for u,v in [(a,b),(c,d),(a-c,b-d),(a+c,b+d)]:
        if u!=v and 0<=u/(u-v)<=1:ts.add(u/(u-v))
    best=(F(1),None)
    for t in sorted(ts):
        h,g=[value(r,t) for r in pair]
        if shared and h+g<0:continue
        regret=max(0,-h,-g)
        spread=max(25,50*(1-t))
        eps=F(regret,spread+regret)
        if eps<best[0]:best=(eps,t)
    return best
def main():
    totals=Counter()
    records=[]
    for i,p in differences().items():
        loose,t=required(p,False); linked,u=required(p,True)
        assert loose<=linked and (loose==0)==(interval(p) is not None)
        totals['strictly harder with shared beliefs']+=int(linked>loose)
        totals['no shared repair below complete replacement']+=int(linked==1)
        totals['shared repair positive and below one']+=int(0<linked<1)
        totals['two strict violations possible at no weight']+=int(all(sum(r[j] for r in p)<0 for j in (0,1)))
        records.append(dict(id=i,independent=str(loose),weight=str(t),shared=str(linked),
                            shared_weight=str(u)))
    s=dict(totals=totals,maximum_independent=str(max(F(r['independent']) for r in records)),
           highest_shared_below_one=str(max(F(r['shared']) for r in records if r['shared']!='1')))
    (root/'uncertainty.json').write_text(json.dumps(dict(summary=s,rows=records),indent=2)+'\n')
    print(s)
if __name__=='__main__':main()
