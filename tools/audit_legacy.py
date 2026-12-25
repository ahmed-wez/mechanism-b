"""Stage legacy Python sources with explicit exclusions and a hashed manifest."""
import argparse
import ast
import csv
import hashlib
import re
import io
import tokenize
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('archive',type=Path)
args=parser.parse_args()
root=Path(__file__).resolve().parents[1]
rows=[]
for source in sorted(args.archive.glob('phase-*/cycle-*/*.py')):
    text=source.read_text()
    reasons=[]
    for label,pattern in [
        ('local path or infrastructure reference',r'/Users/|/workspace/|/private/tmp|root@|ssh\s'),
        ('credential signature',r'BEGIN .*PRIVATE KEY|ghp_[A-Za-z0-9]{20}|sk-proj-'),
        ('specialist content review required',r'cryptanaly|discrete.log|factoriz|\bRSA\b|ECDLP|ML-KEM'),
        ('contact detail review required',r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}')]:
        searchable=text
        if label=='contact detail review required':
            searchable='\n'.join(t.string for t in tokenize.generate_tokens(io.StringIO(text).readline)
                                 if t.type in (tokenize.STRING,tokenize.COMMENT))
        if re.search(pattern,searchable): reasons.append(label)
    try:
        tree=ast.parse(text)
        imports=sorted({node.module or '' for node in ast.walk(tree) if isinstance(node,ast.ImportFrom)} |
                       {a.name for node in ast.walk(tree) if isinstance(node,ast.Import) for a in node.names})
    except SyntaxError:
        reasons.append('syntax requires separate review')
        imports=[]
    disposition='withheld' if reasons else 'staged source, execution unverified'
    relative=source.relative_to(args.archive)
    if not reasons:
        target=root/'legacy'/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(source.read_bytes())
    rows.append([str(relative),hashlib.sha256(source.read_bytes()).hexdigest(),disposition,
                 ' | '.join(reasons),' | '.join(imports)])
with (root/'docs/LEGACY_MANIFEST.csv').open('w') as stream:
    writer=csv.writer(stream)
    writer.writerow(['archive_path','sha256','disposition','reason','imports'])
    writer.writerows(rows)
print('Inventoried',len(rows),'sources. Staged',sum(r[2].startswith('staged') for r in rows),
      'and withheld',sum(r[2]=='withheld' for r in rows))
