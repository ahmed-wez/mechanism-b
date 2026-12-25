"""Select non-text responses from the authors' public workbook; do not retain original identifiers."""
from collections import Counter
from pathlib import Path
import hashlib,json,random,sys
import openpyxl
path=Path(sys.argv[1])
wb=openpyxl.load_workbook(path,read_only=True,data_only=True)
records=[]
audit={}
for index,kind in enumerate(('creative','argumentative')):
    meta=list(wb.worksheets[index].values)[1:]
    survey=list(wb.worksheets[index+2].values)[1:]
    ids=Counter(r[2] for r in survey); obs={r[2]:r for r in survey if ids[r[2]]==1}
    keep=[];reject=Counter()
    for r in meta:
        q=obs.get(r[2]);off=index
        if q is None:reject['no_unique_survey']+=1;continue
        if q[1]!=r[1]:reject['writer_mismatch']+=1;continue
        fields=dict(ideas=q[5+off],alone=q[6+off],understood=q[9+off],satisfied=q[12+off],ownership=q[14+off],reuse=q[16+off])
        if not all(isinstance(v,(int,float)) and 1<=v<=7 for v in fields.values()):reject['invalid_rating']+=1;continue
        n,k=r[6:8]
        if not(0<=k<=n):reject['invalid_counts']+=1;continue
        keep.append(dict(writer=r[1],stamp=r[0].isoformat(),survey=q[0].isoformat(),genre=kind,requests=int(n),accepts=int(k),**{a:int(b) for a,b in fields.items()}))
    records.extend(keep);audit[kind]=dict(meta=len(meta),survey=len(survey),kept=len(keep),reject=reject)
writers=sorted({r['writer'] for r in records});random.Random(392).shuffle(writers)
for r in records:r['writer']=writers.index(r['writer'])
Path('sessions.json').write_text(json.dumps(records,separators=(',',':')))
print(json.dumps(dict(workbook_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),writers=len(writers),sheets=audit),indent=1))
