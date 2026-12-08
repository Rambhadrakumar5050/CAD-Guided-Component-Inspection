"""Select four corresponding coplanar landmarks, in clockwise order."""
import argparse,json
from pathlib import Path
import matplotlib.pyplot as plt
from inspection import load_case,read_rgb,manual_register
p=argparse.ArgumentParser();p.add_argument('--case',required=True);p.add_argument('--real');p.add_argument('--out',required=True);a=p.parse_args()
c=load_case(a.case)
if a.real:c['real']=read_rgb(Path(a.real))
points={}
for key in ('cad','real'):
    fig,ax=plt.subplots();ax.imshow(c[key]);ax.set_title(f'{key}: click four corresponding coplanar corners clockwise');pts=plt.ginput(4,timeout=0);plt.close(fig)
    if len(pts)!=4:raise SystemExit('Four points required')
    points[key]=pts
manual_register(points['cad'],points['real']);Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(points,indent=2));print('Saved',a.out)
