from collections import Counter
from functools import lru_cache

def compile_assay(table, labels):
    counts = Counter()
    @lru_cache(None)
    def plan(belief, depth):
        counts['expanded'] += 1
        labels_here = {labels[start] for start, _ in belief}
        if len(labels_here) == 1 and all(s == t for s,t in belief):
            return ['return', labels_here.pop()]
        if not depth:
            return None
        groups = {}
        for start, t in belief:
            groups.setdefault(table[t][0], []).append((start,t))
        if len(groups) > 1:
            branches = {str(k):plan(tuple(v),depth-1) for k,v in groups.items()}
            if all(p is not None for p in branches.values()):
                return ['read',branches]
        for a in range(2):
            successor = tuple((s,table[t][a+1]) for s,t in belief)
            if successor != belief:
                child = plan(successor,depth-1)
                if child is not None:
                    return ['move',a,child]
        return None
    for depth in range(9):
        policy = plan(tuple((s,s) for s in range(len(table))), depth)
        if policy is not None:
            return policy, depth, dict(counts)
    raise ValueError('No feasible assay within search cap')

