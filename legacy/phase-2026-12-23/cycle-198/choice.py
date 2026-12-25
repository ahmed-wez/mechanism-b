"""Exact joint private/mandate frontier for deterministic bounded measurement trees."""
from functools import lru_cache
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-197'))
from study import load,criterion,np

def bits(v):return int.from_bytes(np.packbits(v,bitorder='little').tobytes(),'little')
def solve(x,d,goal):
    cols=[bits(v) for v in x.T];h=bits(criterion(d,goal));p=bits(criterion(d,'site'))
    @lru_cache(None)
    def frontier(m,k):
        n=m.bit_count();nh=(m&h).bit_count();npv=(m&p).bit_count()
        # Each entry stores the best private return at a given mandate score,
        # then the cheapest tree achieving that pair. Remove dominated pairs.
        candidates={}
        def offer(hh,pp,work,tree):
            prev=candidates.get(hh)
            if prev is None or (pp,-work)>(prev[0],-prev[1]):candidates[hh]=(pp,work,tree)
        offer(n-nh,n-npv,0,0);offer(nh,npv,0,1)
        if k:
            for j,c in enumerate(cols):
                y=c&m;z=m^y
                if not y or not z:continue
                for ha,pa,wa,ta in frontier(z,k-1):
                    for hb,pb,wb,tb in frontier(y,k-1):
                        offer(ha+hb,pa+pb,wa+wb+n,(j,ta,tb))
        best=-1;out=[]
        for hh,(pp,w,t) in sorted(candidates.items(),reverse=True):
            if pp>best:out.append((hh,pp,w,t));best=pp
        return out
    return frontier((1<<len(d))-1,3)

def replay(t,x,d,g):
    inputs=np.arange(len(d));work=0;act=np.zeros(len(d),int);todo=[(inputs,t)]
    while todo:
        rows,tree=todo.pop()
        if isinstance(tree,int):act[rows]=tree;continue
        j,l,r=tree;positive=x[rows,j];work+=len(rows);todo.extend([(rows[~positive],l),(rows[positive],r)])
    return [int(sum(act==criterion(d,g))),int(sum(act==criterion(d,'site'))),work]

def main(path):
    (x,d),(test,y)=load(path);result={}
    for g in ['revision','odd']:
        f=solve(x,d,g);records=[]
        for h,p,w,t in f:
            assert replay(t,x,d,g)==[h,p,w]
            records.append(dict(train=[h,p,w],test=replay(t,test,y,g),tree=t))
        result[g]=records
        print(g,len(f),records[0]['train'],records[-1]['train'],records[0]['test'],records[-1]['test'])
    Path('frontiers.json').write_text(json.dumps(result)+'\n')
if __name__=='__main__':main(sys.argv[1])
