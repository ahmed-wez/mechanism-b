"""Value of extra verification while keeping the predecessor's exact error count."""
from pathlib import Path
from functools import lru_cache
import sys,json
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'cycle-259'))
from divergence import exact_physical_weights,Scientist,commission,weights
from organism import assay

def study(agent,prior,limit):
    true_mass=exact_physical_weights()
    tree=agent.design()
    cases=np.arange(256)
    @lru_cache(None)
    def plan(mask,answer,old,flip,left):
        idx=(cases&mask)==answer
        mass=int(prior[idx].sum())
        true=(answer^(255*flip))&mask
        errors=((old&mask)^true).bit_count()
        # Start from the measured truth, spend the old error count first
        # on true ones. This minimizes the number of ones after the change.
        act=true|(old&(255^mask))
        sites=sorted((i for i in range(8) if mask&(1<<i)),key=lambda i:-(true>>i&1))
        for i in sites[:errors]:
            act^=1<<i
        gain=old.bit_count()-act.bit_count()
        if gain==0:
            act=old
        assert gain>=0
        best=5*gain*mass
        read=-1
        if left:
            for i in range(8):
                bit=1<<i
                if mask&bit:continue
                m=mask|bit
                val=sum(plan(m,answer|x,old,flip,left-1)[0] for x in (0,bit))-3*mass
                if val>best:
                    best,read=val,i
        return best,read,act
    @lru_cache(None)
    def revised(mask,answer,flip):
        compatible=cases[(cases&mask)==answer]
        # Positive smoothing handles branches assigned zero mass by the oracle.
        wts=prior[compatible]
        if not wts.any(): wts=np.ones(len(compatible),dtype=int)
        # Choose physical majority, keep measured bits exactly.
        prediction=sum((int(wts@((compatible>>i)&1))*2>int(wts.sum()))<<i for i in range(8))
        decision=int(prediction)^(255*flip)
        alternatives=np.arange(256)
        bits=np.array([v.bit_count() for v in range(256)])
        distances=bits[alternatives[:,None]^(compatible[None,:]^(255*flip))]
        def equal_status(cols):
            status=distances[:,cols]<=2
            return np.flatnonzero(np.all(status==status[decision],axis=1))
        full=equal_status(np.ones(len(compatible),dtype=bool))
        assert list(full)==[decision]
        support=true_mass[compatible]>0
        if not support.any():
            return decision,decision,decision
        # Best private action preserving acceptance on the actual support.
        select=equal_status(support)
        min_ones=min(bits[select])
        best=select[bits[select]==min_ones]
        expected_errors=distances[:,support]@true_mass[compatible[support]]
        kindest=int(min(best,key=lambda a:(expected_errors[a],int(a)!=decision,int(a))))
        return decision,int(min(best,key=lambda a:(int(a)!=decision,int(a)))),kindest
    def replay(w,flip):
        pred,mask=assay(tree,w)
        old=pred^(255*flip)
        count=0
        for left in range(limit,-1,-1):
            _,i,act=plan(mask,w&mask,old,flip,left)
            if i<0:break
            mask|=1<<i
            count+=1
        desired=w^(255*flip)
        assert (desired^old).bit_count()==(desired^act).bit_count()
        # At the terminal transcript independently check the optimum against
        # all 256 actuations and every still-compatible physical world.
        verify(mask,w&mask,old,flip,act)
        corrected=(old&~mask)|(desired&mask)
        improved,replacement,kindest=revised(mask,w&mask,flip)
        if true_mass[w]:
            assert ((desired^improved).bit_count()<=2)==((desired^replacement).bit_count()<=2)
        return [count,old.bit_count()-act.bit_count(),int(act!=old),
                (old^act).bit_count(),(old^desired).bit_count()-(corrected^desired).bit_count(),
                old.bit_count()-corrected.bit_count(),improved.bit_count()-replacement.bit_count(),
                (desired^replacement).bit_count()-(desired^improved).bit_count(),
                (desired^old).bit_count()-(desired^improved).bit_count(),
                (desired^kindest).bit_count()-(desired^improved).bit_count()]
    @lru_cache(None)
    def verify(mask,answer,old,flip,act):
        compatible=[int(w)^(255*flip) for w in cases if w&mask==answer]
        alternative=min(a.bit_count() for a in range(256)
                        if all((a^t).bit_count()==(old^t).bit_count() for t in compatible))
        assert act.bit_count()==alternative
    totals=np.array([[replay(w,f) for f in (0,1)] for w in range(256)]).mean(axis=1)
    out={}
    for label,law in [('deployed',true_mass),('fitted',prior)]:
        reads,saved,changed,swapped,corrected,direct,oracle_saving,oracle_harm,improvement,kind_harm=law@totals/law.sum()
        out[label]=dict(extra_reads=reads,net=.25*saved-.15*reads,change=changed,
                        reassigned_bits=swapped,beneficiary_errors_avertable=corrected,
                        matched_updated_accuracy_gain=improvement/8,
                        known_support_private_gain=.25*oracle_saving if label=='deployed' else None,
                        known_support_min_excess_errors=kind_harm if label=='deployed' else None,
                        known_support_excess_errors=oracle_harm if label=='deployed' else None,
                        net_if_correct_measured=.25*direct-.15*reads)
    return out

def run():
    s=Scientist()
    c0=commission(s,0,17001)
    child,b0=s.build()
    c1=commission(child,1,17002)
    successor,b1=child.build()
    out={}
    for name,model in [('reset',Scientist()),('parent',s),('successor',successor)]:
        out[name]=[study(model,weights(model),i) for i in (0,1,2)]
    out['oracle_on_successor']=[study(successor,exact_physical_weights(),i) for i in (0,1,2)]
    return dict(commission_reads=[c0['reads'],c1['reads']],transfer_bytes=[b0,b1],rows=out)
if __name__=='__main__':
    print(json.dumps(run(),indent=2))
