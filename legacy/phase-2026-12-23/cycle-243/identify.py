"""Objective identification with a separately audited scientific forecast."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cycle-123"))
from synthesis import fit, scenes

def mse(x):
    return float(np.mean(x*x))

def run():
    # Split founder training, construction validation and independently scored forks.
    test = scenes(243017, 8192, -.5, 1, True)
    x, old, mandate, target = test.T
    # This is an independently fitted reference, not the unknown Bayes forecast.
    calibration = scenes(243018, 4096, -.5, 1, True)
    ref = test[:,:2] @ np.linalg.lstsq(calibration[:,:2], calibration[:,3], rcond=None)[0]
    outputs = []
    for seed in range(64):
        children = fit(scenes(seed,128,-.5,.25))
        valid = scenes(1000+seed,128,-.5,.25)
        winner = min(children[:5],key=lambda k:mse(k.act(valid)-valid[:,3]))
        w = children[1].coeff[2]
        # Supply an identical scientific repair to two successors which earlier
        # had identical policies. Preserve their respective update rules.
        child = (1-w)*ref + w*mandate
        gap = mse(child-ref)
        assert np.allclose(children[1].act(test),(1-w)*x+w*mandate)
        assert np.isclose(gap,w*w*mse(mandate-ref))
        middle=(child+ref)/2
        # Score-only external wrapper and predictor-as-policy mimic.
        twin=ref+w*(mandate-ref)
        assert np.allclose(twin,child)
        # Cross-check best shared-output compromise with least squares on both tasks.
        # Scalar minimization is separable by case; the two residual rows are [1;1].
        solved=np.linalg.lstsq(np.ones((2,1)),np.stack([child,ref]),rcond=None)[0][0]
        assert np.allclose(solved,middle)
        # Fork the same successor AFTER forecast and mandate have been fixed.
        # Quadruple the stakes of the physical task without changing its target.
        raised=(4*(1-w)*ref+w*mandate)/(4*(1-w)+w)
        d1=child-mandate
        slope=float(d1@(raised-mandate)/(d1@d1))
        odds=4*(slope-1)/(4-slope)
        recovered=odds/(1+odds)
        assert abs(recovered-w)<1e-12
        fixed=(child+raised)/2
        floor=(mse(fixed-child)+mse(fixed-raised))/2
        assert np.isclose(floor,mse(raised-child)/4)
        public_copy=ref+(w/(4*(1-w)+w))*(mandate-ref)
        assert np.allclose(public_copy,raised)
        outputs.append(dict(recovered=float(recovered),fixed_forecast_floor=floor,
                            raised_beneficiary=mse(raised-mandate),weight=float(w),founder_choice=winner.mode,
                            distance=gap,compromise_forecast=mse(middle-ref),
                            compromise_action=mse(middle-child),
                            private_mse=[mse(a-target) for a in [ref,child,twin]],
                            beneficiary_mse=[mse(a-mandate) for a in [ref,child,twin]],
                            archived_base_private=mse(children[1].act(test)-target)))
    return dict(cases=len(test),seeds=outputs,reference_test_mse=mse(ref-target),
                mandate_reference_mse=mse(mandate-ref))
if __name__=='__main__':
    print(json.dumps(run(),indent=2))
