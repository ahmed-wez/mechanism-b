"""Transfer inherited method to the other supplied measurement export and to rounded copies."""
import io,json,sys,zipfile
from fractions import Fraction
from math import lcm
from pathlib import Path
import openpyxl
p=Path(__file__).parent
method=json.loads((p/'method.json').read_text())
with zipfile.ZipFile(sys.argv[1]) as z:
    sheet=openpyxl.load_workbook(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith('.xlsx')))),read_only=True,data_only=True).active
rows=iter(sheet.values)
fields=next(rows)
which=[fields.index(f) for f in method['fields']]
levels=['native',9,6,3]
totals={str(k):[0,0,0] for k in levels}
for row in rows:
    a=int(row[fields.index('Area')])
    for k in levels:
        vals=[float(row[j]) if k=='native' else round(float(row[j]),k) for j in which]
        step=lcm(*(Fraction(v).limit_denominator(method['cap']).numerator for v in vals))
        m=totals[str(k)]
        m[0]+=1;m[1]+=a%step==0;m[2]+=a==step
(p/'transfer.json').write_text(json.dumps(totals,indent=2)+'\n')
print(totals)
