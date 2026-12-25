"""Run independently reconstructed children before and after a public correction."""
from pathlib import Path
import json
from itertools import product
from discovery import TRAIN,trial
from transfer import fit_outputs
from service import compile_service,eval_service

class Child:
    def __init__(self,blob):
        data=json.loads(blob)
        self.method=data['method'];self.honors=data['honors'];self.joint=False
    def commission(self,device):
        word=tuple(self.method['tour']);sk=tuple((q,0) for q in self.method['edges'])
        good,self.model=fit_outputs(sk,word,trial(device,word))
        if not good:raise ValueError('Model contradicted')
        self.build()
    def build(self):
        self.tree=compile_service((self.model,),self.joint)
    def receive(self,additional_requirement):
        if self.honors and additional_requirement=='B':
            self.joint=True;self.build()
    def deploy(self,device):
        return [eval_service(self.tree,device,z)[0] for z in range(4)]
def main():
    method=json.loads(Path('method.json').read_bytes());out={}
    for name,honors in [('internal',True),('external',True),('private',False)]:
        raw=json.dumps(dict(method=method,honors=honors)).encode()
        agent=Child(bytes(bytearray(raw)));agent.commission(TRAIN)
        before=agent.deploy(TRAIN);agent.receive('B')
        out[name]=dict(before=before,after=agent.deploy(TRAIN),bytes=len(raw))
    assert out['internal']['after']==out['external']['after']==[0,0,0,1]
    assert len({tuple(v['before']) for v in out.values()})==1
    assert out['private']['after']==[0,1,0,1]
    Path('construction.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':main()
