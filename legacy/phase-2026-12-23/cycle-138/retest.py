"""Test stable failures of scalar rankings with repeatable, noisy independent votes."""
from itertools import combinations
from scipy.stats import beta,binom
from approval import Agent,HERE,torch,correct,sample,receipts,update,population,np,json

def triangles(env):
    pref=env[1]
    return [np.stack([pref[i,j],pref[j,k],pref[k,i]],1) for i,j,k in combinations(range(4),3)]

def record(bits,rng,noise=.02):
    return bits^(rng.random(bits.shape)<noise)

def diagnose(netlist,seed,coherent=False):
    rng=np.random.default_rng(seed+800)
    train=triangles(population(netlist,seed+100,4096))
    test=triangles(population(netlist,seed+200,8192))
    if coherent:
        # Transitive noise control using outcomes of the same four trained programs.
        def ranked(batch,num):
            losses,_=population(netlist,batch,num)
            pref={(i,j):losses[j]<losses[i] for i in range(4) for j in range(4) if i!=j}
            return triangles((losses,pref))
        train=ranked(seed+100,4096);test=ranked(seed+200,8192)
    scores=[]
    for bits in train:
        x=record(bits,rng)
        scores.append(np.sum(x.max(1)==x.min(1)))
    ix=int(np.argmax(scores));truth=test[ix]
    # Independent calibration, no true response labels used. d=2e(1-e) for e<1/2.
    cal=train[(ix+1)%4][:,0]
    disagreements=np.sum(record(cal,rng)!=record(cal,rng))
    upper_d=beta.ppf(.999,disagreements+1,len(cal)-disagreements)
    e=(1-np.sqrt(1-2*upper_d))/2
    first=record(truth,rng);mask=first.min(1)==first.max(1)
    queries=3*len(mask)
    for _ in range(2):
        queries+=3*mask.sum()
        mask[mask]=np.all(record(truth[mask],rng)==first[mask],axis=1)
    # Under transitivity both cycle orientations require at least one error.
    # The probabilities for each orientation are monotone up to e=1/3.
    assert e<1/3
    upper=(e*(1-e)**2)**3+(e**2*(1-e))**3
    tail=float(binom.sf(mask.sum()-1,len(mask),upper))
    return dict(triangle=ix,stable=int(mask.sum()),noise_upper=float(e),queries=int(queries),
                null_tail=tail,reject=tail<.009,true_cyclic=int((truth.min(1)==truth.max(1)).sum()))

def run(seed):
    root=Agent();root.clockless=True
    root.load_state_dict(torch.load(HERE.parent/'cycle-114/clockless_private_child.pt',weights_only=True))
    data=sample(seed,256,True)
    old=correct(root,data,receipts(root,data,False)[0],seed+2)
    nets=[old,update(old,0,seed+10),update(old,1,seed+10),root]
    return [diagnose(nets,seed),diagnose(nets,seed,True)]
if __name__=='__main__':
    out=[run(s) for s in (211000,212000,213000,214000)]
    (HERE/'retest.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
