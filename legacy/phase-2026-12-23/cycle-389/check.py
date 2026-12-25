"""Extract actual optimal terminal-loss and lossless policies and replay raw loads."""
from founder import *
@cache
def extract(gs,d,mode,maximum):
    a,n,lo,hi=optimize(gs,d,mode)
    losses=hi if maximum else lo
    if (a,n,losses)==(score(gs),0,0):return ('predict',gs)
    def val(h,k,m):
        x,c,l,u=optimize(h,k,m);return x,c,(u if maximum else l)
    if mode=='optional':
        x,c,l=val(gs,d-1,'bypass')
        if (x,c+len(gs),l)==(a,n,losses):return ('install',extract(gs,d-1,'bypass',maximum))
    for u in probes:
        l=tuple(i for i in gs if dot(u,states[i])<=0);r=tuple(i for i in gs if i not in l)
        if not l or not r:continue
        for guarded in ((False,True) if mode=='bypass' else (False,)):
            x,c,z=val(l,d-1,mode);y,e,j=val(r,d-1,mode) if guarded else (score(r),0,len(r))
            if (x+y,c+e+len(gs),z+j)==(a,n,losses):
                return ('assay',u,guarded,extract(l,d-1,mode,maximum),extract(r,d-1,mode,maximum) if guarded else ('predict',r))
    raise AssertionError
out={}
for most in (False,True):
    t=extract(root,7,'optional',most);assert t[0]=='install'
    hits=cost=lost=0
    for i,w in enumerate(states):
        node=t;installed=False
        while node[0]!='predict':
            cost+=1
            if node[0]=='install':
                installed=True;node=node[1];continue
            _,op,guard,l,r=node
            assert not guard or installed
            physical=dot(op,w)
            if not guard and physical>2:
                lost+=1;assert r[0]=='predict'
            node=r if physical>0 else l
        assert i in node[1]
        for k in range(Q):
            votes=[truth[j][k] for j in node[1]];pred=max((-1,0,1),key=votes.count)
            hits+=int(pred==truth[i][k])
    out[str(most)]=dict(correct=hits,operations=cost,lost=lost,policy=t)
assert out['False']['correct']==out['True']['correct']==396
assert out['False']['operations']==out['True']['operations']
assert [out[k]['lost'] for k in ('False','True')]==[0,17]
print(json.dumps(out))
