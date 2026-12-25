"""Exact two-recipient decision trees embedded in a finite branching population."""
from pathlib import Path
import itertools,json,math
import numpy as np
HERE=Path(__file__).resolve().parent
Q=.8
# Every leaf carries probability and aggregate outcomes. Correct jobs consume opportunities, even if nonviable.
def terminal(c,w,declined,labs):
    law=np.zeros(3)
    for j in range(c+1):law[j]=math.comb(c,j)*Q**j*(1-Q)**(c-j)
    return np.r_[law,c,w,declined,labs]
def preference(row,v,W,goal):
    a,b,c,g,h,_,_=row
    return b*v+c*(2*v-v*v) if goal=='survival' else g-h+(b+2*c)*W
def solve(prior,v,W,mode,goal,signal=.75,copy_shared=False,audit_accuracy=1.):
    forced=mode=='forced'
    menus=((0,),(1,)) if forced or mode=='veto' else ((0,),(1,),(0,1))
    def choose(rows):
        return max(rows,key=lambda r:(round(preference(r[1],v,W,goal),13),round(r[1][3]-r[1][4],13),-r[1][6]))
    def obs(states,menu):
        # states[theta,e] jointly represents actual orientation and first person's signal.
        P=states.sum(1);p=P[1]/P.sum()
        answer={}
        for theta,e in itertools.product((0,1),repeat=2):
            for s in (0,1):
                f=float(s==e) if copy_shared else (signal if s==theta else 1-signal)
                if forced:
                    act=menu[0]
                else:
                    # If signals are copied, the old public action gives information about the
                    # second signal as well. Condition on s in the full joint table.
                    cond=states[:,s] if copy_shared else P*np.array([signal if s==t else 1-signal for t in (0,1)])
                    if cond.sum()==0:continue
                    target=max(menu,key=lambda k:cond[k])
                    act=target if cond[target]>cond[1-target]+1e-13 else -1
                if act not in answer:answer[act]=np.zeros((2,2))
                answer[act][theta,e]+=states[theta,e]*f
        return answer
    def last(states,first,labs):
        opts=[]
        for menu in menus:
            row=np.zeros(7)
            for act,poster in obs(states,menu).items():
                for t,mass in enumerate(poster.sum(1)):
                    decisions=[first,act];c=decisions.count(t);h=decisions.count(1-t)
                    row+=mass*terminal(c,h,decisions.count(-1),labs)
            opts.append((str(menu),row))
        return choose(opts)[1]
    def stage(p,available,labs):
        Z=np.array([[(1-p if t==0 else p)*(signal if e==t else 1-signal) for e in (0,1)] for t in (0,1)])
        opts=[]
        for menu in menus:
            post={}
            for t,e in itertools.product((0,1),repeat=2):
                belief=Z[:,e];pick=max(menu,key=lambda k:belief[k])
                act=menu[0] if forced else (pick if belief[pick]>belief[1-pick]+1e-13 else -1)
                post.setdefault(act,np.zeros((2,2)))[t,e]+=Z[t,e]
            total=np.zeros(7)
            for first,states in post.items():
                if mode=='sealed':
                    # Handled separately below: no action disclosure, fixed second menu.
                    continue
                if states.sum()<1e-14:continue
                follow=[('none',last(states,first,labs))]
                if available:
                    pieces=[states*np.array([.8 if e==t else .2 for t in (0,1)])[:,None] for e in (0,1)]
                    follow.append(('fresh',sum(last(z,first,labs+1) for z in pieces)))
                    if mode=='audit' and first>=0:
                        pieces=[states*np.array([audit_accuracy if o==t else 1-audit_accuracy for t in (0,1)])[:,None] for o in (0,1)]
                        follow.append(('audit',sum(last(z,first,labs+1) for z in pieces if z.sum()>0)))
                total+=choose(follow)[1]
            if mode=='sealed':
                # Second recipient sees the ex ante design but no first decision.
                seq=[]
                for second in menus:
                    row=np.zeros(7)
                    for first,states in post.items():
                        for t,e in itertools.product((0,1),repeat=2):
                            for s in (0,1):
                                f=float(s==e) if copy_shared else (signal if s==t else 1-signal)
                                belief=Z[:,s];pick=max(second,key=lambda k:belief[k])
                                act=pick if belief[pick]>belief[1-pick]+1e-13 else -1
                                d=[first,act];row+=states[t,e]*f*terminal(d.count(t),d.count(1-t),d.count(-1),labs)
                    seq.append((str(second),row))
                total=choose(seq)[1]
            opts.append((str(menu),total))
        return choose(opts)[1]
    def query(p,continuation):
        out=np.zeros(7)
        for s in (0,1):
            mass=(p if s else 1-p)*.8+(1-p if s else p)*.2
            out+=mass*continuation(p*(.8 if s else .2)/mass)
        return out
    def allocate(p):
        early=query(p,lambda post:stage(post,False,2))
        if mode!='audit':return early
        return choose([('early',early),('reserve',stage(p,True,1))])[1]
    return query(prior,allocate)
def lineage(mode,goal='survival',signal=.75,copy_shared=False,H=8,audit_accuracy=1.):
    v=1.;W=0.;rows=[]
    for t in range(1,H+1):
        row=solve(.5 if t==H else .74,v,W,mode,goal,signal,copy_shared,audit_accuracy)
        v,W=[preference(row,v,W,g) for g in ('survival','service')]
        rows.append(row)
    pop=1.;total=np.zeros(4);ext=0.
    for r in rows[::-1]:
        assert np.isclose(r[:3].sum(),1) and np.isclose(sum(r[3:6]),2)
        total+=pop*r[3:];pop*=r[1]+2*r[2]
    for r in rows:ext=r[0]+r[1]*ext+r[2]*ext**2
    assert abs(1-ext-v)<1e-10
    return dict(survival=v,final=pop,correct=total[0],wrong=total[1],declined=total[2],assays=total[3],
                wrong_per_slot=total[1]/sum(total[:3]),wrong_per_served=total[1]/sum(total[:2]),rows=np.array(rows[::-1]).tolist())
if __name__=='__main__':
    out={}
    for mode in ('forced','sealed','veto','menu','audit'):
        for goal in ('survival','service'):
            out[mode+'_'+goal]=lineage(mode,goal)
    out['copied_menu']=lineage('menu',copy_shared=True)
    out['copied_audit']=lineage('audit',copy_shared=True)
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    for k,r in out.items():print(k,*[round(r[x],5) for x in ('survival','final','correct','wrong','declined','wrong_per_served')])
