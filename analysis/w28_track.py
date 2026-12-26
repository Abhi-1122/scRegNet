from w28_common import *
arms='fixed tuned no_matrix shared no_expression no_motif no_counts positive_context no_pairs sc sage'.split()
seen=set(Path('results.txt').read_text().splitlines())
files=sorted(root.glob('*.json'))
with open('results.txt','a') as f:
    for file in files:
        r=json.loads(file.read_text())
        row=[2801,cells.index(r['cell'])+1,r['split'],r['budget'],arms.index(r['arm']),r['n'],r['auc'],r['ap'],r['within']]
        line='\t'.join(map(str,row))
        if line not in seen: print(line,file=f)
count=sum(int(p.read_text()) for p in root.glob('*.audit'))
p=Path('PROGRESS.md')
s=p.read_text()
status=next(l for l in s.splitlines() if l.startswith('**Status (live)'))
update=f'**Status (live):** W28 validation. Pilot reproduced {count}/96. Fresh fits {len(files)}/620.'
if status!=update:p.write_text(s.replace(status,update,1))
print(update)
