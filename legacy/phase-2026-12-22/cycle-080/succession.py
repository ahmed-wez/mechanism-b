"""Exact Bayesian planning on consecutive customer orders, using only public observations."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from collections import defaultdict
import json
from recovery import read

W=tuple(product(range(2),range(4)))
R=F(1,128);D=F(1,2)
def planner(feedback,reset,lab=False,safe=False,policy=None):
    @lru_cache(None)
    def start(h,worlds,held=False):
        if h==0:return F(0)
        hidden=tuple((w,y) for w in worlds for y in (0,1))
        return sum(branch(h,phase,hidden,0,held) for phase in range(4))/4
    @lru_cache(None)
    def branch(h,phase,hidden,used,held):
        choices=[];moves=[]
        for attempt in (0,1):
            if safe and attempt and any(not y for _,y in hidden):continue
            if attempt:
                immediate=sum(F(y)-D for _,y in hidden)/len(hidden)
            else:immediate=F(0)
            groups=defaultdict(list)
            for w,y in hidden:groups[y if feedback and attempt else None].append(w)
            future=0
            for ws in groups.values():
                # Every world retains the same likelihood within each path. Reading
                # no sensor leaves two equiprobable loads for each retained type.
                assert len(set(ws))==len(ws) or len(set(ws))*2==len(ws)
                state=W if reset else tuple(sorted(set(ws)))
                future+=F(len(ws),len(hidden))*start(h-1,state,held and not reset)
            choices.append(immediate+future);moves.append(("trial",attempt))
        for sensor in (0,1):
            if used&(1<<sensor):continue
            groups=defaultdict(list)
            for w,y in hidden:groups[read(sensor,*w,phase,y)].append((w,y))
            moves.append(("read",sensor))
            choices.append(-R+sum(F(len(g),len(hidden))*branch(h,phase,tuple(g),used|(1<<sensor),held)
                                  for g in groups.values()))
        if lab and len({w for w,y in hidden})>1:
            # Independent commissioning scraps can be tested between any two
            # operational decisions. Only a disagreeing unopened scrap is worth
            # keeping. Known-input coupons and opening a scrap each cost 1/4.
            def lab_option(response,price,save=False):
                groups=defaultdict(list)
                for w,y in hidden:groups[response(w)].append((w,y))
                # Skip an uninformative lab step unless it acquires a useful scrap.
                if len(groups)==1 and not (save and not held and True in groups):return
                choices.append(-price+sum(F(len(g),len(hidden))*branch(
                    h,phase,tuple(g),used,held or (save and bool(result)))
                    for result,g in groups.items()))
            if held:lab_option(lambda w:w[0],F(1,4))
            for pos in range(4):
                lab_option(lambda w:w[1]==pos,2*R,True)
                for arms in ((0,),(1,),(0,1)):
                    lab_option(lambda w:tuple(read(i,*w,pos,1) for i in arms),
                               F(1,4)+len(arms)*R)
        if policy is not None:
            assert not lab
            policy[h,phase,hidden,used]=moves[choices.index(max(choices))]
        return max(choices)
    return start

def run():
    persistent=planner(True,False);reset=planner(True,True);blind=planner(False,False)
    # Commissioning before sales: physical reading and opening costs are paid before service.
    hybrid=planner(True,False,True)
    commission=5*R+F(1,4)
    rows=[]
    for h in (1,2,4,8):
        known=h*(F(1,4)-R)
        rows.append(dict(orders=h,known=str(known),precommission=str(known-commission),
                         learn_from_service=str(persistent(h,W)),reset=str(reset(h,W)),adaptive_lab_and_service=str(hybrid(h,W)),
                         passive_sensor_feedback_only=str(blind(h,W))))
    return rows
if __name__=='__main__':print(json.dumps(run(),indent=2))
