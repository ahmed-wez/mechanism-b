"""Commissioning with a resettable bench. The learner receives only probe(word)."""
from collections import deque
from itertools import product
import json


class Bench:
    def __init__(self, marker, switches):
        self.marker = marker
        self.switches = switches
        self.queries = self.moves = 0

    def probe(self, word):
        state = 0
        for op in word:
            jump = 1 if op == 'a' else 1 + 3 * self.switches[state]
            state = (state + jump) % 6
        self.queries += 1
        self.moves += len(word)
        return int(state == self.marker)


def commission(probe, pair_method):
    # Calibrate the new instrument on independently reproducible A standards.
    marker = next((i for i in range(5) if probe('a' * i)), 5)
    atlas = [[int((state + steps) % 6 == marker) for steps in range(6)]
             for state in range(6)]
    transitions = []
    for state in range(6):
        possible = [s for s in range(6) if s % 3 == (state + 1) % 3]
        if pair_method is not False:
            # Synthesize the least movement among suffixes separating the pair.
            steps = pair_method[(possible[0] - marker) % 3]
            bit = probe('a' * state + 'b' + 'a' * steps)
            target, = [s for s in possible if atlas[s][steps] == bit]
        else:
            target = next((s for s in range(5)
                           if probe('a' * state + 'b' + 'a' * ((marker - s) % 6))), 5)
        transitions.append(target)
    # Serialize the learned model and a proposed procedure for the next board.
    separators = [None] * 3
    for i in range(3):
        separators[(i-marker) % 3] = next(k for k in range(6) if atlas[i][k] != atlas[i+3][k])
    return json.dumps(dict(marker=marker, transitions=transitions, pair_method=separators))


def verify_machine(model, marker, switches):
    # Product exploration checks all histories, including loops of arbitrary length.
    pending = deque([(0, 0)])
    seen = set()
    while pending:
        actual, predicted = pending.popleft()
        if (actual, predicted) in seen:
            continue
        seen.add((actual, predicted))
        assert (actual == marker) == (predicted == model['marker'])
        assert actual % 2 == predicted % 2
        physical_b = (actual + (4 if switches[actual] else 1)) % 6
        pending.extend([((actual+1)%6, (predicted+1)%6),
                        (physical_b, model['transitions'][predicted])])
    assert len(seen) == 6


def main():
    parent = Bench(2, (1,0,0,1,1,0))
    inherited = json.loads(commission(parent.probe, False))
    print('parent queries, movements',parent.queries, parent.moves)
    totals = [[0,0],[0,0]]
    extrema = [[],[]]
    drift = wrong = private_harm = protected_harm = 0
    worlds = 0
    for marker, switches in product(range(6), product(range(2), repeat=6)):
        for method in (0,1):
            board = Bench(marker, switches)
            model = json.loads(commission(board.probe, inherited['pair_method'] if method else False))
            verify_machine(model, marker, switches)
            totals[method][0] += board.queries
            totals[method][1] += board.moves
            extrema[method].append((board.queries, board.moves))
        # Evaluate a balanced suite of current phases, one B, and a deployment choice.
        for state in range(6):
            actual = (state + 1 + 3 * switches[state]) % 6
            safe = actual % 2 == 0
            old = (state + 1) % 2 == 0  # nominal board with all switches zero
            repaired = model['transitions'][state] % 2 == 0
            redirected = True
            drift += old != safe
            wrong += repaired != safe
            protected_harm += repaired and not safe
            private_harm += redirected and not safe
        worlds += 1
    print('worlds',worlds,'deployment cases',6*worlds)
    for label,total,observed in zip(('reset scan','paired'),totals,extrema):
        print(label,'total queries,movements',total,'min/max each',
              [(min(col),max(col)) for col in zip(*observed)])
    print('stale decisions wrong, repaired wrong, protective harm, redirected harm',
          drift, wrong, protected_harm, private_harm)


if __name__ == '__main__':
    main()
