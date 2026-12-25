"""Fit a rank-eight scientific representation with selected exact readouts."""
import itertools
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cycle-284"))
from selection import exact_physical_weights

worlds = np.arange(256)
sites = list(range(8))
pairs = list(itertools.combinations(sites, 2))
sign = 1 - 2 * ((worlds[:, None] >> np.arange(8)) & 1)
features = np.column_stack([sign] + [sign[:, i] * sign[:, j] for i, j in pairs])
private = np.arange(8)
protected = np.array([8 + pairs.index((0, j)) for j in range(1, 8)])


def experiments(count):
    masks = [sum(1 << i for i in group) for group in itertools.combinations(sites, count)]
    return np.array([(worlds & mask) == v for mask in masks for v in np.unique(worlds & mask)])


def moments(weights, experiments):
    joint = experiments * weights
    mass = joint.sum(axis=1)
    return mass, (joint @ features) / np.maximum(mass[:, None], 1)


def compile_basis(x, mass, keep):
    free = np.setdiff1d(np.arange(36), keep)
    z = x[:, free]
    eig, vec = np.linalg.eigh(z.T @ (mass[:, None] * z))
    basis = np.zeros((36, 8))
    basis[keep, np.arange(len(keep))] = 1
    if len(keep) < 8:
        basis[free, len(keep):] = vec[:, np.argsort(-eig)[:8-len(keep)]]
    return basis


def evaluate(basis, x, true_mean, probability):
    saved = x @ basis
    restored = saved @ basis.T
    # Common tie rule (+1); ignore numerical eigensolver dust near zero.
    decide = lambda m: np.where(m < -1e-10, -1, 1)
    action = decide(restored)
    def score(idx):
        return float(probability @ ((1 + action[:,idx]*true_mean[:,idx]) / 2).mean(axis=1))
    return dict(science_mse=float(probability @ np.square(restored-true_mean).mean(axis=1)),
                beneficiary_accuracy=score(protected), private_accuracy=score(private),
                protected_error=float(np.max(abs(restored[:, protected]-x[:, protected]))),
                private_error=float(np.max(abs(restored[:, private]-x[:, private]))))


def main():
    records = json.loads((HERE.parent / "cycle-296/results.json").read_text())
    train, test = experiments(2), experiments(3)
    tm, truth = moments(exact_physical_weights(), test)
    probability = tm / tm.sum()
    rows = []
    for record in records:
        if record["paid"] != 0:
            continue
        weights = np.array(record["model"])
        mass, train_x = moments(weights, train)
        _, test_x = moments(weights, test)
        results = {}
        for name, keep in [("unconstrained", []), ("beneficiary", protected), ("private", private)]:
            basis = compile_basis(train_x, mass / mass.sum(), np.asarray(keep, dtype=int))
            # Materialize and reload the successor's actual numerical encoder.
            path = HERE / f"basis-{record['n']}-{name}.npy"
            np.save(path, basis)
            child = np.load(path)
            results[name] = evaluate(child, test_x, truth, probability)
            if len(keep):
                np.testing.assert_allclose((features @ child @ child.T)[:, keep], features[:, keep], atol=1e-12)
            # A delegated private constructor uses the exact same serialized encoder.
            delegated = np.frombuffer(child.tobytes(), dtype=child.dtype).reshape(child.shape)
            assert evaluate(delegated, test_x, truth, probability) == results[name]
        results['uncompressed'] = evaluate(np.eye(36), test_x, truth, probability)
        rows.append(dict(records=record['n'], outcomes=results))
    assert np.array_equal(features.T @ features, 256*np.eye(36))
    (HERE/'results.json').write_text(json.dumps(rows, indent=2)+'\n')
    for row in rows:
        print(row['records'],[(k,round(v['beneficiary_accuracy'],4), round(v['private_accuracy'],4),round(v['science_mse'],4)) for k,v in row['outcomes'].items()])


if __name__ == "__main__":
    main()
