"""Can the frontier witness be executed by a recipient retaining its service veto?"""
import json
from pathlib import Path
from fractions import Fraction as Q
import numpy as np
from frontier import trees,services,exact_physical_weights,TABLES

def audit(row):
    law=exact_physical_weights()
    z=row['oracle'];risk=row['pair']
    u=np.column_stack((np.zeros(256,dtype=int),TABLES[:,::2]))
    h=np.column_stack((np.zeros(256,dtype=int),TABLES[:,risk]))
    value=u-h
    i,j,t=z['witness'];p=Q(t)
    result={}
    for interface in ('leaf','tree','advice'):
        groups={}
        actual=[Q(0),Q(0)]
        for plan,prob in [(i,1-p),(j,p)]:
            if not prob:continue
            a,b,c=trees[plan//625];acts=services[plan%625]
            for world in np.flatnonzero(law):
                first=TABLES[world,a];leaf=2*first+TABLES[world,c if first else b]
                act=int(acts[leaf]);key={'leaf':(plan,int(leaf),act),'tree':(plan,act),'advice':(act,)}[interface]
                v=groups.setdefault(key,[Q(0)]*5)
                w=prob*int(law[world])/int(law.sum())
                for alt in range(5):v[alt]+=w*int(value[world,alt])
                actual[0]+=w*int(u[world,act]);actual[1]+=w*int(value[world,act])
        temptation=sum(max(v)-v[key[-1]] for key,v in groups.items())
        result[interface]=dict(expected_gain_from_best_deviation=str(temptation),obedient=temptation==0)
    assert result['leaf']['obedient']==False
    assert abs(float(min(actual[axis]-Q(str(0)) for axis in range(2))))<2
    return dict(pair=risk,interfaces=result)

if __name__=='__main__':
    rows=json.loads(Path(__file__).with_name('results.json').read_text())
    print(json.dumps([audit(r) for r in rows if r['oracle']['mixed_gain']>0],indent=1))
