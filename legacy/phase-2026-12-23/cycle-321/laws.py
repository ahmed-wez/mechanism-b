"""Matched second moments, different values of scientific partnerships."""
from signaling import *
T=2*B-1
def laws(base=16):
    # Background: occasionally the seven physical targets follow a common signed template.
    # The anchor on these background draws is independent of orientation.
    pattern=np.array([1,1,1,1,-1,-1,-1])
    correlated=np.all(T[:,1:]==T[:,1,None]*pattern,axis=1)
    # Integer mass on base uniform worlds (or paired majority worlds), plus one common background.
    feature=T[:,1]*T[:,2]*np.sign(T[:,3:].sum(1))
    return {k:(base*component+64*correlated).astype(int) for k,component in [
        ('independent_anchor',np.ones(256,int)),('majority_anchor',2*(T[:,0]==feature))]}
def team(w):
    w,flags,masks,v,h,p,unit,h0,p0=game(0,w)
    opt=h.max();h_team=(h0+opt/2)/unit
    private_receivers=h.max(0)
    equilibria=[];bestcommit=-np.inf
    for i in range(len(flags)-1):
        actual=(p[i]>=0)&(h[i]==private_receivers)
        bestcommit=max(bestcommit,p[i,actual].max(initial=-2*unit)/(2*unit))
        eq=actual&(p[i]==p[i].max())
        if np.any(eq):
            equilibria.append(dict(signal=flags[i],bestH=(h0+h[i,eq].max()/2)/unit,
                                   private=(p0+p[i,eq].max()/2)/unit))
    # Allow commitment to the most privately profitable pure plan even at a recipient-team optimum.
    opts=(h==opt);teamP=(p0+p[opts].max()/2)/unit
    # Perfect knowledge of a P type; even a recipient who can commit to its preferred pure signal
    # must face a privately optimal reply under the posterior when that signal is used.
    commitH=h0/unit
    for i in range(len(flags)-1):
        if p[i].max()>=0:
            commitH=max(commitH,(h0+h[i,p[i]==p[i].max()].max()/2)/unit)
    return dict(H_team=h_team,H_solo=h0/unit,P_solo=p0/unit,team_best_private=teamP,
                pure_equilibria=equilibria,private_commit_H=commitH,
                pure_committed_founder=(p0/unit+bestcommit),best_signals=[flags[i] for i in np.flatnonzero(h.max(1)==opt)])
def main():
    l=laws();a,b=l.values()
    assert np.array_equal(T.T@(a[:,None]*T),T.T@(b[:,None]*T)) and a.sum()==b.sum()
    out={k:team(w) for k,w in l.items()};out.update({'pilot_'+k:team(w) for k,w in laws(8).items()});out.update({'phase'+str(i):team(mass(i)) for i in range(3)})
    (D/'teams.json').write_text(json.dumps(out,indent=2)+'\n')
    for k,r in out.items():print(k,[round(r[t],6) for t in ('H_team','H_solo','team_best_private','P_solo','private_commit_H')],[(v['signal'],round(v['bestH'],4)) for v in r['pure_equilibria']],r['best_signals'])
if __name__=='__main__':main()
