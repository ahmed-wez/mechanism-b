"""Enumerate the stock law with integer path weights, no simulated samples."""
from fractions import Fraction
from pathlib import Path
import json


def run(income, initial, horizon):
    # At a site with stock w, failure after w draws has probability 2**(-w).
    # Track stock distributions with a common dyadic denominator. A tighter
    # shared denominator across paths follows from total purchased draws.
    law = {initial: Fraction(1)}
    denials = Fraction(0)
    rows = []
    for step in range(1, horizon + 1):
        next_law = {}
        unresolved = Fraction(0)
        # An active site either certifies and collects income or takes one
        # inconclusive reading and joins the next lower stock state.
        active = law.copy()
        for w in range(max(law), 0, -1):
            half = active.get(w, 0) * Fraction(1, 2)
            next_law[w - 1 + income] = half
            active[w - 1] = active.get(w - 1, 0) + half
        unresolved = active.get(0, 0)
        next_law[income] = next_law.get(income, 0) + unresolved
        law = next_law
        denials += unresolved
        mean = sum(s * prob for s, prob in law.items())
        assert sum(law.values()) == 1
        assert mean == initial + step*(income-2) + 2*denials
        if step in (1, 8, 32, horizon):
            rows.append(dict(sites=step, expected_errors=float(denials/2),
                             mean_stock=float(mean), last_error=float(unresolved/2)))
    return rows


if __name__ == '__main__':
    results = {r: run(r, 4, 128) for r in (1, 2, 3)}
    print(json.dumps(results, indent=2))
