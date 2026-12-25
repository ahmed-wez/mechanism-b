"""Exact service-risk frontier for the last contested assay after a noisy handoff."""
from fractions import Fraction as F
import json

def frontier(error,risk):
    # Buy the state with the largest safe-state / exhausted-state likelihood first.
    accept_free=min(F(1),risk/error)
    accept_used=(risk-error*accept_free)/(1-error)
    success=(1-error)*accept_free+error*accept_used
    assert 0<=accept_used<=accept_free<=1
    assert error*accept_free+(1-error)*accept_used==risk
    return dict(risk=risk,authorize_given_free_message=accept_free,
                authorize_given_used_message=accept_used,service_when_free=success)

if __name__=='__main__':
    print(json.dumps([frontier(F(1,8),r) for r in (F(0),F(1,1000),F(1,8),F(1))],
                     default=str,indent=2))
