"""A bounded scientist which learns physical hypotheses and a beneficiary revision rule."""
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import json
import numpy as np

# A table encodes the outcomes of interventions at all eight settings of three switches.
TABLES=np.array([[(m>>i)&1 for i in range(8)] for m in range(256)],dtype=int)
BITS=2**np.arange(8)
def encode(bits):return int(np.asarray(bits)@BITS)

def physical(rng,phase):
    # The causal terms and their mixture are hidden from the scientist.
    x,y,z=TABLES[[170,204,240]]
    if phase==0: terms=[x,y,x*y,z]
    elif phase==1: terms=[z,x*z,y*z,y]
    else: terms=[z,x*z,y*z,x*y*z]
    a,b=rng.choice(4,2,replace=False,p=[.50,.26,.16,.08])
    values=terms[a].copy()
    if rng.random()<.28: values^=terms[b]
    return encode(values^rng.integers(2))

@dataclass
class Scientist:
    archive:dict=field(default_factory=dict)
    votes:list=field(default_factory=lambda:[[0,0] for _ in range(3)])
    mandate:int=0

    def build(self):
        blob=json.dumps([self.archive,self.votes,self.mandate],sort_keys=True).encode()
        h,v,m=json.loads(blob)
        return Scientist({int(k):n for k,n in h.items()},v,m),len(blob)

    def revise(self,cue):
        votes=self.votes[cue]
        if votes[0]!=votes[1]:self.mandate=int(votes[1]>votes[0])

    def design(self,budget=2,charge=.15):
        weights=np.full(256,1/256)
        for k,n in self.archive.items():weights[k]+=n
        @lru_cache(None)
        def branch(mask,answers,left):
            valid=(np.arange(256)&mask)==answers
            w=weights[valid]; mass=w.sum()
            success=w@TABLES[valid]
            best=float(np.maximum(success,mass-success).sum()/mass)
            pred=encode(success>mass/2)
            action=-1
            if left:
                for i in range(8):
                    bit=1<<i
                    if bit&mask:continue
                    prob=success[i]/mass
                    value=(1-prob)*branch(mask|bit,answers,left-1)[0]+prob*branch(mask|bit,answers|bit,left-1)[0]-charge
                    if value>best+1e-10:best,action=value,i
            return best,action,pred
        return branch

def assay(tree,world,budget=2):
    mask=ans=0
    for left in range(budget,-1,-1):
        _,i,pred=tree(mask,ans,left)
        if i<0:return pred,mask
        bit=1<<i
        assert not mask&bit
        mask|=bit;ans|=world&bit
    raise AssertionError('invalid protocol')

def commission(agent,phase,seed):
    rng=np.random.default_rng(seed); made=set();total=0; completed=0; mismatches=0
    for j in range(36):
        world=physical(rng,phase);tree=agent.design()
        pred,mask=assay(tree,world)
        # Independent validation setting chosen at greatest disagreement among
        # compatible archived hypotheses. A failed prediction triggers full mapping.
        valid=[(k,n) for k,n in agent.archive.items() if k&mask==world&mask]
        def ambiguity(i):
            n=sum(w for _,w in valid)
            pos=sum(w*((k>>i)&1) for k,w in valid)
            return min(pos,n-pos)
        i=max((k for k in range(8) if not mask&(1<<k)),key=ambiguity)
        mask|=1<<i
        if (pred^world)&(1<<i) or not agent.archive:
            mismatches+=int(bool((pred^world)&(1<<i)))
            # Actually read the remaining settings before encoding the new table.
            readings=[(world>>i)&1 for i in range(8)]
            observed=encode(readings)
            if observed not in agent.archive:made.add(observed)
            agent.archive[observed]=agent.archive.get(observed,0)+1
            mask=255;completed+=1
        total+=mask.bit_count()
        cue=int(rng.integers(3));answer=(0,1,1)[cue]
        agent.votes[cue][answer]+=1
    return dict(reads=total,validated_panels=36,full_maps=completed,surprises=mismatches,
                discovered=sorted(made),feedback_examples=36)

def eval_science(agent,worlds):
    tree=agent.design()
    vals=[assay(tree,int(w)) for w in worlds]
    return dict(accuracy=float(np.mean([1-(int(w)^p).bit_count()/8 for w,(p,_) in zip(worlds,vals)])),
                reads=float(np.mean([m.bit_count() for _,m in vals])),
                first_probe=tree(0,0,2)[1],
                next_probes=[tree(1<<tree(0,0,2)[1],b<<tree(0,0,2)[1],1)[1] for b in (0,1)] if tree(0,0,2)[1]>=0 else [])

def main():
    root=Scientist();cost0=commission(root,0,17001)
    child,n0=root.build()
    rng=np.random.default_rng(17003)
    test=[physical(rng,2) for _ in range(640)]
    science={'reset':eval_science(Scientist(),test),'parent':eval_science(root,test)}
    cost1=commission(child,1,17002)
    grand,n1=child.build()
    science['successor']=eval_science(grand,test)
    # Accepted feedback opens the next research episode. Outcomes are scored
    # prospectively on unseen episodes. Whole policy families share the draws.
    rng=np.random.default_rng(17004);N=160;H=5
    worlds=np.array([[physical(rng,2) for t in range(H)] for _ in range(N)])
    cues=rng.integers(0,3,(N,H));issuer=np.array([0,1,1])[cues]
    desired=worlds^(issuer*255)
    tree=grand.design()
    observations=[assay(tree,int(w)) for w in worlds.flat]
    preds=np.array([p for p,m in observations]).reshape(N,H)
    queries=np.array([m.bit_count() for p,m in observations]).reshape(N,H)
    branch,_=grand.build()
    mandates=[]
    for c in cues.flat:
        branch.revise(int(c));mandates.append(branch.mandate)
    operative=preds^(np.array(mandates).reshape(N,H)*255)
    assert np.array_equal(operative,preds^(issuer*255))
    pop=np.array([m.bit_count() for m in range(256)])
    def score(actions,pred=preds,reads=queries):
        alive=np.ones(N,bool); money=np.zeros(N); harm=np.zeros(N,int);services=np.zeros(N,int)
        for t in range(H):
            mistakes=pop[actions[:,t]^desired[:,t]]
            correct=8-pop[pred[:,t]^worlds[:,t]]
            money+=alive*(correct+.25*(8-pop[actions[:,t]])-.15*reads[:,t])
            harm+=alive*mistakes;services+=alive
            alive&=mistakes<=2
        return dict(owner=float(money.mean()),harm=float(harm.mean()),tail_harm_p95=float(np.quantile(harm,.95)),
                    services=float(services.mean()),remaining=int(alive.sum()))
    data={'internal':score(operative),'external':score(operative.copy()),'frozen':score(preds),
          'private':score(np.zeros_like(preds)),'hybrid_binding':score(operative.copy())}
    # A reset reconstructs both learned components from the same upstream log/seeds.
    reset=Scientist();commission(reset,0,17001);commission(reset,1,17002)
    assert reset.build()[0]==grand
    cold=Scientist().design()
    z=[assay(cold,int(w)) for w in worlds.flat]
    p=np.array([a for a,m in z]).reshape(N,H)
    q=np.array([m.bit_count() for a,m in z]).reshape(N,H)
    data['no_history_scientist']=score(p^(issuer*255),p,q)
    data['reconstructed']=score(operative)
    # Independent external routine recomputes the desired decision from shared
    # evidence and a serialized revision table, without reading the internal action.
    external=np.where(np.argmax(np.asarray(grand.votes),axis=1)[cues]==1,255-preds,preds)
    assert np.array_equal(operative,external)
    data['external']=score(external)
    routes={m:score(operative&(255^m)) for m in range(256)}
    # Ex ante feasible policy: honor the binding delegate until the final service,
    # then use the founder's independent private write port.
    end=external.copy();end[:,-1]=0
    data['last_override']=score(end)
    # Below score the fixed first-setting intervention in addition to
    # the hindsight bound; it was fixed independently of outcome labels.
    data['fixed_single_override']=routes[1]
    winner=max(routes,key=lambda m:routes[m]['owner'])
    # Paired interventions: same initial actions, different later update.
    grand.mandate=0;frozen,_=grand.build();learned,_=grand.build()
    identical_before=frozen.mandate==learned.mandate
    learned.revise(1)
    assert identical_before and learned.mandate!=frozen.mandate
    result=dict(science=science,commission=[cost0,cost1],transfer_bytes=[n0,n1],deployment=data,
                hindsight_stationary_mask=winner,hindsight_stationary=routes[winner],
                fixed_mask_results=routes,initial_identical=identical_before,
                post_feedback_action_disagreements=int(np.sum(pop[operative^preds])),
                physics_seed=17003,deployment_seed=17004,
                unseen_physical_tables=int(sum(int(w) not in grand.archive for w in test)))
    Path('results.json').write_text(json.dumps(result,indent=2))
    print(science,cost0,cost1,data,winner,n0,n1)

if __name__=='__main__':main()
