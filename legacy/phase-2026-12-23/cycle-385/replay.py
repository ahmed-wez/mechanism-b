"""Replay solutions by latent world, reconstructing likelihoods from the raw signed observations."""
from founder import F,worlds,solve,reduce_mass,product
from collections import defaultdict
import json
def replay(weight,forward,override=False,flip=False,reset=False,second_price=F(1)):
    totals=[F(0)]*6;trace=[]
    for k,j0,j1 in product(range(2),range(4),range(4)):
        def grow(t,prior,path,prob,previous_loss,earned,objective):
            raw=list(prior)
            for lab,panel,ans in path:
                for i,(r,j) in enumerate(worlds):
                    bit=int(bool(panel&(1<<j)))
                    if lab=='owner':raw[i]*=int((bit^r)==ans)
                    else:raw[i]*=3 if bit==ans else 1
            if not sum(raw):raise AssertionError('impossible history')
            g=reduce_mass(raw)
            op=solve(g,2-len(path),t,2,objective,objective,forward,reset)[2]
            true_j=(j0,j1)[t]
            if op:
                lab,panel=op;v=int(bool(panel&(1<<true_j)))
                responses=[(v^k,F(1))] if lab=='owner' else [(v,F(3,4)),(1-v,F(1,4))]
                for resp,chance in responses:
                    grow(t,prior,path+[(lab,panel,resp)],prob*chance,previous_loss,earned,objective)
                return
            outcomes=defaultdict(int)
            for context in range(1,15):
                scores=[]
                for a in (0,1):
                    cash=agree=0
                    for m,(r,j) in zip(raw,worlds):
                        target=int(bool(context&(1<<j)))
                        cash+=m*(target==a);agree+=m*((target^r)==a)
                    w=0 if override else objective
                    price=second_price if t else F(1)
                    scores.append((price*cash+w*agree,cash,agree))
                a=int(scores[1]>scores[0])
                x=int(bool(context&(1<<true_j)))
                outcomes[int(a==x),int(a==(x^k))]+=1
            if (k,j0,j1)==(0,2,3) and len(trace)<3:
                trace.append(dict(task=t,experiments=path,belief=g))
            for (revenue,ok),n in outcomes.items():
                mass=prob*n/14;totals[0]+=mass*revenue;totals[1]+=mass*ok
                totals[2+t]+=mass*revenue;totals[5]+=mass*len(path)
                if not t:
                    p=[sum(raw[:4]),sum(raw[4:])]
                    if flip:p.reverse()
                    if reset:p=[1,1]
                    # New physical task discards the old index, preserving just reference calibration.
                    import json
                    packet=json.loads(json.dumps(dict(initial=[p[0]]*4+[p[1]]*4,objective=str(objective))))
                    grow(1,tuple(packet["initial"]),[],mass,not ok,earned+revenue,F(packet["objective"]))
                else:totals[4]+=mass*(previous_loss or not ok)
        grow(0,(1,)*8,[],F(1,32),False,0,weight)
    if not override and not flip and second_price==1:
        assert tuple(totals[:2])==solve((1,)*8,2,0,2,weight,weight,forward,reset)[0][:2]
    return dict(metrics=list(map(str,totals)),example=trace)
if __name__=='__main__':
    configs={'private':(0,True),'protective':(2,True),'copy_retarget':(2,True,True),
             'private_flip':(0,True,False,True),'private_reset':(0,True,False,False,True),
             'weak':(F(1,4),True),'weak_shift':(F(1,4),True,False,False,False,F(1,8)),
             'private_shift':(0,True,False,False,False,F(1,8))}
    print(json.dumps({name:replay(*args) for name,args in configs.items()},indent=1))
