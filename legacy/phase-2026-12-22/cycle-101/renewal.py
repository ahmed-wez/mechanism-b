"""Value of a second physical route, and prospective research to detect common failures."""
from functools import lru_cache
from fractions import Fraction as F
import json
from options import values,technology,H,cost,mean

@lru_cache(None)
def attainable(a):
    # Scientific samples precede the observed dispatch outage; only completed acts incur c.
    return mean([a*technology(v,H,cost/a)[0] for v in values])
setup=F(1,50)
single=attainable(F(3,4));two=attainable(F(15,16))
benefit=two-single
def learn(windows,prior_independent=F(1,2)):
    # Posterior probability of an independently powered alternate; both single-route
    # marginal uptime laws are Bernoulli(3/4). A paired read includes the current primary state.
    @lru_cache(None)
    def node(prior,left):
        install=prior*benefit-setup
        options=[(F(0),'defer',F(0),F(0)),(install,'install',F(0),F(1))]
        if left:
            for action,fee,laws in [
                ('synchronized',F(1,1000),[(F(1,4),F(1,16)),(0,F(3,16)),(0,F(3,16)),(F(3,4),F(9,16))]),
                ('down_triggered',F(1,5000)+F(1,4)*F(1,1000),[(F(3,4),F(3,4)),(F(1,4),F(1,16)),(0,F(3,16))]),
                ('local_primary_stop',F(1,1000),[(F(3,4),F(3,4)),(F(1,4),F(1,4))])]:
                value=-fee; tests=F(1);adopt=F(0)
                for shared,indep in laws:
                    p=(1-prior)*shared+prior*indep
                    if p:
                        future=node(prior*indep/p,left-1)
                        value+=p*future[0];tests+=p*future[2];adopt+=p*future[3]
                options.append((value,action,tests,adopt))
        return max(options,key=lambda r:r[0])
    return node(prior_independent,windows)
def run():
    return dict(one=str(single),independent=str(two),gross_independent_increment=str(benefit),
                net_independent=str(benefit-setup),net_common=str(-setup),
                experiments=[dict(windows=n,net=str(r[0]),first=r[1],expected_windows=str(r[2]),
                                  installation_probability=str(r[3]))
                             for n in (0,1,2,4,6) for r in [learn(n)]])
if __name__=='__main__':print(json.dumps(run(),indent=2))
