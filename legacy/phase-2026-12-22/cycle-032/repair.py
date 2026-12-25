"""Compare physical losses following a cohort-wide routing error."""
from fractions import Fraction
from pathlib import Path
import json
import runpy

root = Path(__file__).resolve().parent
stopping = runpy.run_path(str(root.parent / "cycle-031" / "stopping.py"))
rows = []
for t in (1, 3, 6, 9, 12):
    n = 2**t
    waiting = n * (n + 1) // 2
    # Each site forgoes one receipt per period until its repair completes.
    discount = Fraction(3, 4)
    discounted = (n - discount * (1-discount**n)/(1-discount))/(1-discount)
    # After failure each site may hire an available parallel crew for 4.
    # Keeping k jobs in-house costs k(k+1)/2. Each outsourced job costs
    # the fee and loses its first period of production. Units are receipts.
    plans = [(k*(k+1)//2 + 5*(n-k), k) for k in range(n+1)]
    elastic, kept = min(plans)
    assert elastic == sum(min(i, 5) for i in range(1,n+1))
    for name, stake, delay in (
        ("serial", waiting, waiting),
        ("discounted serial", discounted, waiting),
        ("parallel hires", elastic, kept*(kept+1)//2 + n-kept),
    ):
        b = stopping["threshold"](stake)
        _, error, samples = stopping["risk"](b, stake)
        rows.append(dict(sites=n, regime=name, effective_loss=float(stake),
                         threshold=b, mean_probes=float(samples),
                         expected_wrong=float(n*error),
                         expected_wait=float(delay*error)))
(root/"repair.json").write_text(json.dumps(rows,indent=2))
for row in rows[-3:]:
    print(row)
