"""Independent backward/forward checks without the belief-state solver."""
from itertools import product
from collections import Counter
from math import comb


def optimum(layers, start):
    # Independent exhaustive path evolution, retain best prefix at each parity.
    front={start:0}
    for layer in layers:
        next_front={}
        for parity,score in front.items():
            next_front[1-parity]=max(next_front.get(1-parity,-1),score)
            if layer & (1<<parity):
                next_front[parity]=max(next_front.get(parity,-1),score+1)
        front=next_front
    return max(front.values())


def greedy(layers, start):
    parity=start
    result=0
    for layer in layers:
        if layer & (1<<parity):
            result+=1
        else:
            parity=1-parity
    return result


def main():
    cases=0
    for layers in product(range(4),repeat=6):
        for start in (0,1):
            assert greedy(layers,start)==optimum(layers,start)
            cases+=1
    print('arbitrary six changing layers, including both starts:',cases)
    certificates=[]
    hist=Counter()
    for mask in range(64):
        seen=set()
        zeros=set()
        used=set()
        phase=gain=harm=errors=0
        for _ in range(60):
            attempt=phase not in zeros
            long=bool(mask & (1<<phase)) and attempt
            if long:
                used.add(phase)
            elif attempt:
                zeros.add(phase)
                errors+=1
            seen.add(phase)
            phase=(phase+(4 if long else 1))%6
            gain+=long
            harm+=phase%2
        hist[errors]+=1
        certificates.append((gain,sum(1<<i for i in used),harm))
    print('greedy mistake histogram',dict(sorted(hist.items())))
    print('greedy gain,harm sums',sum(v[0] for v in certificates),sum(v[2] for v in certificates))
    # Recover indispensability by inspecting all proper subsets, without the optimizer.
    required=[m for m in range(64) if not any(
        sub!=m and sub&m==sub and certificates[sub][0]==certificates[m][0]
        for sub in range(64))]
    print('nonredundant laws by forward gain',required)


if __name__=='__main__':
    main()
