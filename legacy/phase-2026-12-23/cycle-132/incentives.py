import json,math
from authority import np,ROOT,scenes
def run():
    sci=json.loads((ROOT/'results.json').read_text());r=json.loads((ROOT/'authority.json').read_text())
    v=float(np.mean([x['False']['mse']-x['True']['mse'] for x in sci]))
    def avg(name,k):return np.mean([x['outcomes'][name][k] for x in r])
    g=avg('joint','private')-avg('private','private')
    h=avg('private','beneficiary')-avg('joint','beneficiary')
    sec=np.mean([x['restricted_marginal'] for x in r])
    delta=.95;D=4
    limit=0;max_scaled_gain=0;squared=[]
    for seed in (165000,166000,167000,168000):
        p,m,t,_=scenes(seed+1,16384)
        ref=(p+m)/2
        assert np.max(abs(ref))<2
        limit=max(limit,2*np.max(abs(t-ref)))
        slopes=[]
        for step in (.1,.01,.001,.0001):
            u=ref+step*p
            gain=np.mean((ref-t)**2-(u-t)**2)
            penalty=np.mean(((u-ref)/D)**2)
            slopes.append(float(gain/penalty))
            assert gain>0
            max_scaled_gain=max(max_scaled_gain,gain/(np.mean(abs(u-ref))/D))
        squared.append(slopes)
    values={}
    # h and k are in recipient units, g and v in founder units.
    for name,stake in [('restricted_linear_slope',sec),('full_action_lipschitz_sufficient',D*limit)]:
        n=math.floor((g+(1-delta)*stake/delta)/v)+1
        capital=delta*(n*v-g)/(1-delta)
        assert capital>stake
        values[name]=dict(jobs=n,critical_cost_per_label=float(h/n),discounted_continuation=capital)
    return dict(value=v,g=g,h=h,delta=delta,scale=D,limit=limit,max_scaled_gain=max_scaled_gain,
                squared_ratios=squared,examples=values)
if __name__=='__main__':
    x=run();(ROOT/'incentives.json').write_text(json.dumps(x,indent=2)+'\n');print(x)
