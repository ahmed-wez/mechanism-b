"""Distinguish objective commitment, tie conventions and outside service under perturbation."""
from laws import *
def assess(w):
    w,flags,_,v,h,p,u,h0,p0=game(0,w)
    best=h.max(0);br=h==best;team=h.max()
    pH=int(v[0][-2,v[1][-2]==h0].max()) # full H outside with founder-favorable ties
    share=np.array([.5]*16+[1.,0.])
    outside_penalty=(1-share)*(p0-pH)
    whole=p/(2*u)+p0/u-outside_penalty[:,None]/u
    bestH=whole[h==team].max()
    Hreply=(h==h.max(1,keepdims=True))&(h>=0)&br
    bestH_eq=whole[Hreply].max()
    favorable=(p0/u+np.where(br,p,-10*u).max(0)/(2*u)).max()
    least=np.where(br,p,10*u).min(0);i=int(least.argmax())
    pessimistic=p0/u+least[i]/(2*u)
    eq=np.array([(p[i]==p[i].max())&(p[i]>=0) for i in range(len(flags))])&br
    private=(p0/u+p[eq].max()/(2*u))
    choices=np.argwhere((h==team)&(abs(whole-bestH)<1e-10))
    sig,program=map(int,choices[0])
    return dict(P0=p0/u,H0=h0/u,best_private_H_outside=pH/u,cooperative_H=h0/u+team/(2*u),
                full_H_private=bestH,max_full_H_equilibrium=bestH_eq,P_equilibrium_private=private,
                favorable_commit=favorable,pessimistic_commit=pessimistic,
                faithful_signal=flags[sig],faithful_plan=program,
                commitment_plan=i,commitment_best_replies=[flags[k] for k in np.flatnonzero(br[:,i])])
def main():
    w=laws()['majority_anchor']
    # A new component places equal probability on all zeros and all ones.
    # Its arbitrarily small positive mass breaks every outside beneficiary tie.
    component=np.zeros(256,int);component[[0,255]]=w.sum()//2
    out={}
    for key,ww in [('matched',w),('one_in_101',100*w+component),('one_in_10001',10000*w+component)]:
        out[key]=assess(ww);print(key,out[key])
    (D/'construction.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
