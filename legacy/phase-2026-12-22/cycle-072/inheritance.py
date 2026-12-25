"""Run the recorded trigger on a new production cohort and audit source drift."""
import json
from fractions import Fraction as F
from pathlib import Path
from market import produce, words

def replay(stock, book, trigger):
    value = completions = purchases = F(0)
    for d in range(2):
        branch = tuple(w for w in book if w[0] == d)
        if not branch:
            continue
        test = d == trigger
        groups = [tuple(w for w in branch if w[1] == j) for j in range(2)] if test else [branch]
        for group in filter(None, groups):
            cash, fulfilled = produce(*stock, group, 16)
            weight = F(len(group), len(book))
            value += weight * (cash - F(test, 8))
            completions += weight * fulfilled
            purchases += weight * test
    return list(map(str, (value, completions, purchases)))

def main():
    triggers = json.loads(Path(__file__).with_name('fork-method.json').read_text())['first_stage']
    rows = []
    for stock in ((1, 2), (2, 1)):
        d = triggers[str(stock)]
        cohort = tuple(w for w in words for _ in range(1 if w[0] == d else 3))
        inherited = replay(stock, cohort, d)
        reset = replay(stock, cohort, None)
        assert inherited[1:] == ['1', '1/4'] and reset[1] == '7/8'
        rows.append(dict(stock=stock, inherited=inherited, blind=reset,
                         max_extra_transfer_cost=str(F(inherited[0])-F(reset[0]))))
    return rows

if __name__ == '__main__':
    print(json.dumps(main(), indent=2))
