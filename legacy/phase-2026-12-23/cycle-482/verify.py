"""Independent raw-path replay of posterior decisions through eight rounds."""
from itertools import product
import math
import study

for qreal in [study.q, study.held]:
    for reward in [[-1,1],[-4,1]]:
        expected = study.deploy(reward, qreal, 8)
        for world, p in enumerate(study.worlds):
            count = 0.
            for t in range(1,9):
                for path in product((0,1), repeat=t):
                    def likelihood(q):
                        return math.prod(q if bit else 1-q for bit in path)
                    value = sum(likelihood(q)*((1-w)*reward[0]+w*reward[1])
                                for q,w in zip(study.q, study.worlds))
                    count += likelihood(qreal[world]) * (value>1e-13)
            assert abs(expected[world]['approved'] - count) < 1e-10
print("Passed eight path-enumeration comparisons.")
