"""Sequential reliability repair, independent least-squares verification and coupling witnesses."""
from study import *
from scipy.optimize import linprog
s=json.loads(Path('results.json').read_text())
test=[z for z in pairs if fold(z[1]['writer'])=='test']
packets=[s['baseline_packet'],s['child_packet']]
# Only include scores from surveys submitted strictly before the next forecast origin.
results={}; delayed=False
for a,r in test:
    who=r['writer'];past=results.setdefault(who,[])
    visible=[v for v in past if v['survey']<min(r['stamp'],r['survey'])]
    delayed|=len(visible)!=len(past)
    old=np.array([v['losses'] for v in visible]).sum(0) if visible else np.zeros(2)
    w=np.exp(-.5*(old-old.min()));w/=w.sum()
    p=np.array([predict(z,a,r) for z in packets]);y=int(r['alone']>4)
    past.append(dict(survey=r['survey'],losses=(p-y)**2,combined=float((w@p-y)**2)))
per={}
for i,rows in results.items():
    sums=np.sum([v['losses'] for v in rows],axis=0);mixed=sum(v['combined'] for v in rows)
    per[i]=dict(n=len(rows),regret=float(mixed-min(sums)),mixed=mixed/len(rows))
    if not delayed:assert per[i]['regret']<=2*np.log(2)+1e-10
# Obtain feasible range of the upper-right cell from a four-coordinate probability simplex.
table=s['bounds'];p,h,t=map(F,(table['p'],table['h'],table['t']))
A=[[1,1,1,1],[0,0,1,1],[0,1,0,1]];b=[1,float(p),float(h)]
ends=[]
for direction in (-1,1):
    z=linprog([0,0,0,direction],A_eq=A,b_eq=b,bounds=(0,1),method='highs');assert z.success
    ends.append(z.x[-1])
def var(t):
    means=[(float(h)-t)/(1-float(p)),t/float(p)]
    return sum(w*(x-float(h))**2 for w,x in zip([1-float(p),float(p)],means))
assert np.allclose([var(float(t))-max(map(var,ends)),var(float(t))],table['h_minus_other'])
# Refit via augmented-design least squares rather than normal equations.
train=[z for z in pairs if fold(z[1]['writer'])!='test']
for packet in packets:
    X=np.array([features(a,r,packet['q']) for a,r in train]);y=np.array([r['alone']>4 for a,r in train])
    v=weights(train)**.5;penalty=np.eye(X.shape[1])*.5;penalty[0,0]=0
    coef=np.linalg.lstsq(np.vstack([X*v[:,None],penalty]),np.r_[v*y,np.zeros(X.shape[1])],rcond=None)[0]
    assert np.allclose(coef,packet['coef'])
print(json.dumps(dict(delayed=delayed,mixed=float(np.mean([d['mixed'] for d in per.values()])),
    max_regret=max(d['regret'] for d in per.values()),writers=len(per),lp_endpoints=ends),indent=1))
