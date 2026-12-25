"""Compile a policy; pass only verifiable readings and surviving explanations to new receivers."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
from specimen import tree,H,bit,READS
def key(trace):return ''.join(str(x) for x in trace)
def compile_tree(go):
    bundle={}
    def visit(rows,path):
        op=go(rows)[-1]
        if op is None:
            phases=sorted({r[0] for r in rows})
            local=[next((j for j in (0,1) if all(not (g!=j and f==p) for f,g,y in rows)),None)
                   for p in range(4)]
            bundle[key(path)]=dict(certified_remote=[p for p in range(4) if p not in phases],local=local)
        else:
            bundle[key(path)]=dict(read=op)
            for b in (0,1):visit(tuple(r for r in rows if bit(r,op)==b),path+(b,))
    visit(H,());return bundle
def run():
    d=Path(__file__).parent
    bundle={name:compile_tree(tree(12,m)) for name,m in [('local',0),('sponsored',5)]}
    p=d/'procedures.json';p.write_text(json.dumps(bundle,indent=2)+'\n')
    bundle=json.loads(p.read_text())
    out={}
    for name,program in bundle.items():
        paid=valid=miss=0;fund=F(0);max_cost=0
        for world in H:
            path='';cash=5;escrow=F(5,2)
            while 'read' in program[path]:
                cash-=1;assert cash>=0
                path+=str(bit(world,program[path]['read']))
            cert=program[path];paid+=5-cash;max_cost=max(max_cost,5-cash)
            if name=='sponsored':
                pay=F(5,4)*(len(cert['certified_remote'])-1)
                escrow-=pay;cash+=pay;fund+=pay;assert escrow>=0
            for phase,y in product(range(4),(0,1)):
                reader=cert['local'][phase]
                assert reader is not None and bit((*world[:2],y),(reader,phase))==y
                for new_g in (0,1):
                    if phase not in cert['certified_remote']:miss+=1;continue
                    assert bit((world[0],new_g,y),(0,phase))==y
                    valid+=1
        out[name]=dict(verified_remote=valid,withheld=miss,private_checks=len(H)*8,
                       mean_study=str(F(paid,len(H))),peak_study=max_cost,
                       mean_payment=str(fund/len(H)))
    return out
if __name__=='__main__':print(json.dumps(run(),indent=2))
