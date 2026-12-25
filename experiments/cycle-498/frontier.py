"""Derived finite model weights from archived commissioning. No human records."""
import numpy as np
import json
from pathlib import Path
_data=json.loads(Path(__file__).with_name("laws.json").read_text())
raw_laws=[np.array(w,dtype=np.int64) for w in _data["weights"]]
TABLES=np.array(_data["tables"],dtype=int)
laws=np.array(raw_laws,dtype=float)
laws/=laws.sum(axis=1)[:,None]
