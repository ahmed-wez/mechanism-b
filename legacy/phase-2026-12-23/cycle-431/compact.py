"""Compile a learned device to predictive states and transport a decision rule."""
from collections import Counter
from itertools import product
import json
from pilot import Bench, commission


def compile_model(outputs, edges):
    def index(values):
        names = {}
        return [names.setdefault(v, len(names)) for v in values]
    blocks = index(outputs)
    while True:
        refined = index([(blocks[i], *(blocks[j] for j in row)) for i,row in enumerate(edges)])
        if refined == blocks:
            break
        blocks = refined
    table = [None] * len(set(blocks))
    for i, block in enumerate(blocks):
        table[block] = tuple(blocks[j] for j in edges[i])
    return blocks, table


def main():
    sizes = Counter()
    for marker, flips in product(range(6),product(range(2),repeat=6)):
        model = json.loads(commission(Bench(marker,flips).probe, False))
        edges = [((i+1)%6,j) for i,j in enumerate(model['transitions'])]
        coarse,_ = compile_model([i%3 for i in range(6)],edges)
        # Serialize in marker-first coordinates, making raw state indices unreliable.
        order = [(marker+i)%6 for i in range(6)]
        remapped = [tuple(order.index(j) for j in edges[i]) for i in order]
        blocks, table = compile_model([i==marker for i in order],remapped)
        sizes[len(set(coarse)), len(table)] += 1
        state = blocks[order.index(0)]
        decisions = {}
        for steps in range(6):
            decisions[state] = steps%2==0
            state = table[state][0]
        for i in range(6):
            q = blocks[order.index(i)]
            assert decisions[q] == (i%2==0)
            for op in (0,1):
                j = (i+1+(3*flips[i] if op else 0))%6
                assert decisions[table[q][op]] == (j%2==0)
        assert any(len({i%2 for i in range(6) if coarse[i]==k})==2 for k in coarse)
    print('minimal coarse and refined states, counts',dict(sizes))


if __name__ == '__main__':
    main()
