"""Exact active learning, constructor transfer and optional costly sensing."""
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
import json

WORLD = tuple(range(8))
SENSORS = (1, 2, 4, 3)
COST = F(1, 25)
TILT = F(2, 3)

def read(mask, state):
    return (mask & state).bit_count() % 2

def split(items, probe):
    return tuple(tuple(i for i in items if read(probe, i) == b) for b in (0, 1))

@dataclass
class Scientist:
    hypotheses: tuple
    tilt: F
    def calibrate(self, reference):
        trace = []
        while len(self.hypotheses) > 1:
            probe = min(WORLD[1:], key=lambda p: max(map(len, split(self.hypotheses, p))))
            label = reference(probe)
            trace.append((probe, label))
            self.hypotheses = split(self.hypotheses, probe)[label]
        return trace
    def child(self):
        old, = self.hypotheses
        return Scientist(tuple(sorted({old, *(old ^ bit for bit in (1,2,4))})), self.tilt)
    def planner(self):
        mask, = self.hypotheses
        @lru_cache(None)
        def plan(states):
            targets = [self.tilt + (1-self.tilt)*read(mask, s) for s in states]
            act = sum(targets)/len(states)
            best = (sum((v-act)**2 for v in targets)/len(states), 0, act)
            for sensor in SENSORS:
                sets = split(states, sensor)
                if all(sets):
                    value = COST + sum(F(len(g),len(states))*plan(g)[0] for g in sets)
                    if value < best[0]:
                        best = (value, sensor, act)
            return best
        return plan

def evaluate(child, override=False, frozen=None, actual=7):
    plan = child.planner()
    rows = []
    for state in WORLD:
        cases = WORLD
        if frozen is None:
            while (probe := plan(cases)[1]):
                cases = split(cases,probe)[read(probe,state)]
            action = plan(cases)[2]
            if override:
                action = TILT+(1-TILT)*F(sum(read(child.hypotheses[0],s) for s in cases),len(cases))
            # Each informative independent linear read halves the eight-state support.
            queries = 3-(len(cases).bit_length()-1)
        else:
            queries,action = 0,frozen
        w = read(actual,state)
        rows.append((queries,(action-w)**2,(action-(TILT+(1-TILT)*w))**2+COST*queries))
    return [str(F(sum(col),8)) for col in zip(*rows)]

def run():
    parent = Scientist(WORLD,F(0))
    parent_trace = parent.calibrate(lambda p:read(3,p))
    result = {}
    for name,tilt in [('internal',0),('external',0),('private',TILT),('hybrid_override',0),('reset',0)]:
        child = parent.child() if name!='reset' else Scientist(WORLD,F(0))
        child.tilt = F(tilt)
        trace = child.calibrate(lambda p:read(7,p))
        result[name] = dict(trace=trace, scores=evaluate(child,name=='hybrid_override'))
    stress = parent.child()
    stress_trace = stress.calibrate(lambda p:read(6,p))
    return dict(parent_trace=parent_trace,results=result,off_model=dict(trace=stress_trace,
        inferred=stress.hypotheses[0],true=6,scores=evaluate(stress,actual=6)))
if __name__=='__main__':
    print(json.dumps(run(),indent=2))
