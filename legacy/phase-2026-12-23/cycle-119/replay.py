"""Apply a real serialized update, reboot it and measure reversibility in float32."""
import io,json
from pathlib import Path
import numpy as np
import torch
from handoff import prior,build,DATA,METHODS,model,pred,choices

def run():
    number=int.from_bytes(Path('descriptor.bin').read_bytes(),'big')
    assert 1<=number<=240
    coord,slot=divmod(number-1,20)
    displacement=(-1 if slot<10 else 1)*2.**((slot%10)-5)
    ck=torch.load(prior/'lineage.pt',weights_only=True)
    net=model(19);net.load_state_dict(ck['human'])
    blocks,_=build(DATA);x,y,*_=blocks[4];x=x[:,:,METHODS.index(ck['method'])]
    original=pred(net,x);start=net[2].weight.detach().clone()
    with torch.no_grad():net[2].weight[0,coord]+=displacement
    wire=io.BytesIO();torch.save(net.state_dict(),wire);wire.seek(0)
    child=model(19);child.load_state_dict(torch.load(wire,weights_only=True))
    revised=pred(child,x)
    with torch.no_grad():child[2].weight[0,coord]-=displacement
    repaired=pred(child,x)
    def stars(score):
        c=choices(score);return float(np.mean(c*y[:,0]+(1-c)*y[:,1]))
    estimate=json.load(open('results.json'))['metrics']['one_byte']['stars']
    assert abs(stars(revised)-estimate)<1e-4
    return dict(displacement=displacement,coordinate=coord,pairs=len(y),stars_after_reboot=stars(revised),
                repaired_parameter_max_error=float((child[2].weight.detach()-start).abs().max()),
                repaired_choice_disagreements=int(np.sum(choices(original)!=choices(repaired))),
                score_max_repair_error=float(np.max(abs(original-repaired))))
if __name__=='__main__':print(json.dumps(run(),indent=2))
