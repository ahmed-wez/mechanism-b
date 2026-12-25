"""Reload executable science and control at the actual generation boundary."""
from itertools import product
import json
from pathlib import Path
import numpy as np
from authority import Scientist, commission, make_model, TABLES


class Resident:
    def __init__(self, scientist, rights):
        self.scientist = scientist
        self.rights = rights
        self.value, self.decoder = make_model(scientist)

    def child_image(self):
        child, _ = self.scientist.build()
        control = self.rights[2]
        return json.dumps([child.archive, child.votes, child.mandate, [control]*3],
                          sort_keys=True).encode()

    @classmethod
    def load(cls, image):
        hist, votes, mandate, rights = json.loads(image)
        return cls(Scientist({int(k): n for k, n in hist.items()}, votes, mandate), rights)

    def run(self, settings, targets, owner, world, mandate):
        s, a, _ = self.rights
        scores = [sum(self.value[q,h] for h in targets) if s else self.value[q,owner]
                  for q in settings]
        q = settings[int(scores[1] > scores[0]+1e-10)]
        pred = self.decoder[q, (world>>q)&1, targets]
        return (q, *(pred^mandate if a else np.zeros_like(pred)))


root = Scientist()
commission(root, 0, 17001)
trained, _ = root.build()
commission(trained, 1, 17002)
tree = json.loads(Path('results.json').read_text())['tree']
sizes = []
for identity, rights in enumerate(product((0,1), repeat=3)):
    parent = Resident(trained, rights)
    image = parent.child_image()
    child = Resident.load(image)
    sizes.append(len(image))
    assert not np.shares_memory(child.value, parent.value)
    assert child.scientist.archive == parent.scientist.archive
    node = tree
    while 'id' not in node:
        gen, w, b = node['e']
        obs = (child if gen else parent).run([0,1],[0,2],1,w,b)
        node = node['branches'][str(tuple(map(int,obs)))]
    assert node['id'] == identity
print('Verified all eight live parent/offspring pairs. Checkpoint lengths:', sizes)
