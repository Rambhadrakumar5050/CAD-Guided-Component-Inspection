"""Reproduce the five supplied-image experiments using documented plane landmarks."""
import argparse, subprocess, sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--dino',action='store_true');a=p.parse_args()
root=Path(__file__).resolve().parent
for photo in sorted((root/'data/case1').glob('BG_00*.png')):
    cmd=[sys.executable,'main.py','--case','data/case1','--real',str(photo),'--reference','data/case1/BG_00.png','--points','points/case1.json','--out',f'outputs/calibrated/{photo.stem}']
    subprocess.run(cmd+(['--dino'] if a.dino else []),cwd=root,check=True)
subprocess.run([sys.executable,'main.py','--case','data/case2','--points','points/case2.json','--out','outputs/calibrated/case2']+(['--dino'] if a.dino else []),cwd=root,check=True)
