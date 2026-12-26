from pathlib import Path
from csv import DictReader
import time
cells=['hESC','hHEP','mESC','mHSC-E']
arms=['fixed','feature_gmm','masked_gmm','calibrated','feature_stack','masked_stack','both_stack']
seen=set(Path('results.txt').read_text().splitlines())
while True:
    files=sorted(Path('analysis/out/w29gmm').glob('*_*_?0.csv'))
    with open('results.txt','a') as f:
        for p in files:
            for r in DictReader(p.read_text().splitlines()):
                row=[2905,cells.index(r['cell'])+1,r['split'],r['budget'],arms.index(r['arm']),r['auc'],r['ap'],r['within']]
                line='\t'.join(map(str,row))
                if line not in seen:
                    print(line,file=f)
                    seen.add(line)
    if len(files)==40: break
    time.sleep(12)
