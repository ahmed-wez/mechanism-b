"""Remove public phase and output-only channels; all input features recur on every step."""
import json
import torch
from mixed import Agent,boot,sample,evaluate,track
from curriculum import search,learn

def run(s):
    protocol,_=search(716+s);torch.manual_seed(991+s)
    initial=Agent();initial.clockless=True
    parent=learn(boot(initial),1,protocol,44000+1000*s,240)
    direct=learn(boot(initial),0,protocol,44000+1000*s,240)
    targets={'human_parent':parent,'private_parent':direct}
    for key,w in [('private_child',0),('human_child',1)]:
        targets[key]=learn(boot(parent),w,protocol,87000+1000*s,64,teacher=parent)
    targets['private_retrained']=learn(boot(direct),0,protocol,87000+1000*s,64,teacher=direct)
    targets['human_grandchild']=learn(boot(targets['private_child']),1,protocol,93000+1000*s,64,teacher=parent)
    z=sample(83000+s,512,True);cal=sample(84000+s,256,True)
    if s==0:
        for key in ('human_parent','private_child','human_grandchild'):
            torch.save(targets[key].state_dict(),'clockless_'+key+'.pt')
    with torch.no_grad():
        pr=track(parent,z)[3];out={}
        for key,net in targets.items():
            out[key]=evaluate(net,z,cal)
            out[key]['probe_change']=float((track(net,z)[3]-pr).square().mean())
    return out
if __name__=='__main__':print(json.dumps([run(s) for s in range(6)],indent=2))
