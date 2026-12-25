"""Repeat original cycle 161 with all random-panel addresses removed from training."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
source = Path(__file__).resolve().parents[1]/'cycle-161'/'anchors.py'
code = source.read_text()
needle = '    earlier=full.copy()'
assert code.count(needle)==1
code = code.replace(needle,'    full[random>0]=0\n'+needle)
result = Path('audit161.json').resolve()
sys.argv[1:] = [str(Path(sys.argv[1]).resolve())]
with tempfile.TemporaryDirectory() as directory:
    os.chdir(directory)
    exec(compile(code,str(source),'exec'),{'__file__':str(source),'__name__':'__main__'})
    result.write_bytes(Path('results.json').read_bytes())
print('Original executable',hashlib.sha256(source.read_bytes()).hexdigest())
