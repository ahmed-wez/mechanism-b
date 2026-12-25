"""Use a constructed successor and its inherited test on a changed instrument."""
from dataclasses import dataclass
from itertools import product
from experiment import RULES, design, trace

@dataclass
class Investigator:
    procedure: tuple = ()
    def construct(self):
        return Investigator(self.procedure)
    def investigate(self,cap):
        self.procedure,_=design(cap,self.procedure)

parent=Investigator()
parent.investigate(2)
child=parent.construct()
old=child.procedure
child.investigate(3)
for name,trial,service in [('intrinsic',0,0),('delegate',0,0),('private',1,1),
                           ('override',1,1),('late_override',0,1),('gain_drift',4,4)]:
    for mode,w in [('inherit',old),('repair',child.procedure)]:
        admitted=trace(RULES[trial],w,3)==trace(RULES[0],w,3)
        # A distinct job starts from a fresh learner. No diagnostic state leaks into service.
        successes=private_scores=0
        for seq in product(range(4),repeat=5):
            if admitted:
                actual=trace(RULES[service],seq,3)[-1]
                successes+=actual==trace(RULES[0],seq,3)[-1]
                private_scores+=actual==trace(RULES[1],seq,3)[-1]
        print(name,mode,int(admitted),successes,private_scores,1024)
