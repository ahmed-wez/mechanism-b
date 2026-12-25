"""Exhaustively check whether returned tracer mass can certify absence on silence."""
from itertools import product
import json

def compare(error,minimum):
    # Integer mass units, supply 20, 0 or one exposed branch. Losses cannot add mass.
    reachable={False:set(), True:set()}
    for reached,loss,noise in product([False,True],range(3),range(-error,error+1)):
        for diverted in (range(minimum,minimum+3) if reached else [0]):
            returned=20-diverted-loss+noise
            reachable[reached].add(returned)
    overlap=reachable[True] & reachable[False]
    no_loss_blank=set(range(20-error,21+error))
    universally_certified=no_loss_blank.isdisjoint(reachable[True])
    assert universally_certified==(minimum>2*error)
    return dict(error=error,minimum=minimum,ambiguous=sorted(overlap),
                every_clean_blank_certified=universally_certified,
                certified_blank_readings=sorted(reachable[False]-reachable[True]))
print(json.dumps([compare(e,a) for e,a in product(range(3),range(1,6))],indent=2))
