"""Execute a serialized observable-history policy without solving or seeing the mechanism type."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
from allocation import solve,WORLD
from commission import Rig

def live(program,joint):
    err=double=den=overflow=0
    for x,y in product(WORLD,repeat=2):
        if x[0]>1 or y[0]>1:continue
        w=joint[2*x[0]+y[0]]*x[3]*y[3]
        if not w:continue
        den+=w;lots=(x,y);seen=[{0},{0}];active=[0,1];errors=checks=0
        history=[x[2][0],y[2][0]]
        while active:
            act=program.get(','.join(map(str,history)))
            if act is None:
                for i in active:
                    # Direct recovery reads up to three cells and scores the actual lane.
                    more=[j for j in range(4) if j not in seen[i]]
                    while len(seen[i])<3:seen[i].add(more.pop(0))
                    reads=[lots[i][2][j] for j in seen[i]]
                    guess=2 if max(reads)==1 else 4
                    errors+=2*guess!=sum(lots[i][2]);checks+=1
                break
            op=act[0]
            if op=='read':
                i,j=act[1:];checks+=len(seen[i])==2;seen[i].add(j);history.append(lots[i][2][j])
            elif op=='test':
                i=act[1];history.append(lots[i][0])
            else:
                pairs=[(act[1],act[2])] if op=='wait' else list(zip(active,act[1]))
                for i,g in pairs:
                    actual=sum(lots[i][2])//2
                    history.append(actual);errors+=g!=actual;active.remove(i)
        err+=w*errors;double+=w*(errors==2);overflow+=w*checks
    return dict(errors=F(err,den),double=F(double,den),overflow=F(overflow,den))
def run():
    models={'linked':(12,0,0,4),'independent':(9,3,3,1)}
    cert=Rig(((0,1),)).experiment((0,),(1,))
    assert cert==(False,) and Rig(((0,),(1,))).experiment((0,),(1,))==(True,)
    # Successor may change its objective or site topology. Run the inherited executable
    # and a recalibrated controller on new customer lots in every positive-weight world.
    path=Path(__file__).with_name('dispatch-method.json')
    data=solve('linked',4096,hard=True,transfer=True)
    path.write_text(json.dumps(dict(first_read=0,requires='linked live register',program=data['program']),indent=2)+'\n')
    prog=json.loads(path.read_text())['program']
    kept={k:live(prog,joint) for k,joint in models.items()}
    for k,v in kept.items():
        assert v['errors']==data[k]['errors'] and v['double']==data[k]['double']
    changed=solve('linked',0,transfer=True)
    independent=solve('independent',4096,hard=True,transfer=True)
    return dict(certificate_before_fork=cert,retained=kept,changed_objective_on_linked=live(changed['program'],models['linked']),
                recertified_after_fork=live(independent['program'],models['independent']),
                dispatch_states=len(prog))
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
