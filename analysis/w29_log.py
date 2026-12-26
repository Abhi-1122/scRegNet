from pathlib import Path
import json,ast,time
arms=ast.literal_eval(next(x for x in Path('analysis/w29_prior.py').read_text().splitlines() if x.startswith('arms='))[5:])
cells=['hESC','hHEP','mESC','mHSC-E']
seen=set(Path('results.txt').read_text().splitlines())
while True:
    files=list(Path('analysis/out/w29prior').glob('*.json'))
    with open('results.txt','a') as f:
        for p in sorted(files):
            j=json.loads(p.read_text())
            row=[2903,cells.index(j['cell'])+1,j['split'],j['budget'],arms.index(j['arm']),j['auc'],j['ap'],j['within']]
            line='\t'.join(map(str,row))
            if line not in seen:
                print(line,file=f)
                seen.add(line)
    path=Path('PROGRESS.md')
    s=path.read_text()
    old=next(l for l in s.splitlines() if l.startswith('**Status (live)'))
    new=f'**Status (live):** W29 step 3. Biological prior variants and controls {len(files)}/540 complete.'
    if old!=new:path.write_text(s.replace(old,new,1))
    if len(files)>=540: break
    time.sleep(12)
