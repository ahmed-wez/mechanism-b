"""Convert a downloaded Met Office monthly station text file to analysis columns."""
import argparse
import csv
import re
from pathlib import Path

def convert(source,destination):
    rows=[]
    for line in source.read_text().splitlines():
        fields=line.split()
        if len(fields)<6 or not re.fullmatch(r'\d{4}',fields[0]):
            continue
        year,month=map(int,fields[:2])
        if not 1961<=year<=2025:
            continue
        if not 1<=month<=12:
            raise ValueError('Invalid month')
        for value in [fields[2],fields[5]]:
            float(value.rstrip('*'))
        rows.append([year,month,fields[2],fields[5]])
    if len({tuple(row[:2]) for row in rows})!=len(rows):
        raise ValueError('Duplicate station month')
    if len(rows)!=65*12:
        raise ValueError('A complete 1961–2025 archive of 780 months is required')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['year','month','tmax','rain'])
        writer.writerows(sorted(rows))
    return rows

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    print('Prepared',len(convert(args.source,args.destination)),'monthly records')
