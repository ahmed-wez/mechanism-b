"""One randomly audited named recipient. Exact scientific incentives under noisy feedback."""
from feedback import *
def main():
    f=train();tab=np.array([tensor(x) for x in f])
    @lru_cache(None)
    def reward(a,b):
        return int((a*tab[0]+b*tab[1]).max(axis=-1).sum(axis=(1,2)).max())
    results=[]
    for name,incorrect,correct in [('symmetric',1,3),('one_sided',0,2)]:
        conflicts=0;welfare_loss=research_gain=0
        for ids in panels:
            sitew=np.array([[f[:,ids[(REL[ids]>>j&1)==a]].sum(axis=1) for a in (0,1)] for j in range(7)])
            total=f[:,ids].sum(axis=1)
            w=sitew.sum(axis=2)
            rev=np.zeros((7,2),np.int64)
            for j,a in product(range(7),range(2)):
                yes=correct*sitew[j,a]+incorrect*(total-sitew[j,a])
                rev[j,a]=reward(*map(int,yes))+reward(*map(int,4*total-yes))
            if name=='symmetric':assert np.all(rev[:,0]==rev[:,1])
            def choose(first,second):
                return np.where(first[:,0]==first[:,1],second[:,1]>second[:,0],first[:,1]>first[:,0]).astype(int)
            h=choose(w,rev);p=choose(rev,w);j=np.arange(7)
            diff=int(sum(w[j,h]-w[j,p]));welfare_loss+=diff;conflicts+=int(diff>0)
            research_gain+=int(sum(rev[j,p]-rev[j,h]))
        scale=int(f[0].sum())
        results.append(dict(name=name,conflicts=conflicts,welfare_loss=welfare_loss/(112*7*scale),
                            scientific_gain=research_gain/(112*7*8*4*scale**2)))
    print(results)
    (HERE/'noise.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
