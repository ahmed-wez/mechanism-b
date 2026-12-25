"""Solve a voluntary ongoing invitation after the recipient reads its own anchor."""
from frontier import *
def main():
    out=[]
    for phase in range(3):
        w=mass(phase);q=w/w.sum();full=Menu(w,False)
        p0=float(full.solve((1,0))[0]);h0=float(full.solve((0,1))[1])
        sign=B[:,0]==0
        p=q*sign;p/=p.sum();best=None
        for k in range(8):
            acts=[]
            for y in range(2):
                mu=p*(B[:,k]==y);acts.append((2*(mu@target[0])>mu.sum()+1e-12).astype(int))
            words=np.array(acts)[B[:,k]]
            correct=(words==target[0]).mean(1);benefit=(words==target[1]).mean(1)
            val=p@correct
            if best is None or val>best[0]+1e-12:best=val,k,np.array(acts),benefit
        val,k,a,b=best
        mimic=2*(q*~sign)@b # conditional benefit if conflicting type pretends to agree
        results=dict(phase=phase,solo_P=p0,solo_H=h0,joined=val,false_invite_H=mimic,probe=k,
                     words=a.tolist(),rate=.5,recurring_P=(p0+val)/2,recurring_H=(h0+val)/2)
        print(results,flush=True);out.append(results)
    (D/'participation.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
