"""Run one inspection or batch all supplied real photos."""
import argparse,json
from pathlib import Path
from inspection import load_case,read_rgb,auto_register,manual_register,inspect,save_results

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--case',default='data/case1'); p.add_argument('--out',default='outputs/case1')
    p.add_argument('--reference',help='Known-good real photo, same camera geometry'); p.add_argument('--real'); p.add_argument('--points'); p.add_argument('--batch',action='store_true')
    p.add_argument('--dino',action='store_true'); p.add_argument('--min-visible',type=int,default=70)
    a=p.parse_args(); folder=Path(a.case); case=load_case(folder)
    if a.batch and (a.real or a.points): p.error('--batch requires independent automatic alignment for each image')
    photos=[folder/'BG_00.png',*sorted(folder.glob('BG_00_TestImage*.png'))] if a.batch else [Path(a.real) if a.real else folder/'BG_00.png']
    matcher=None
    reference=read_rgb(Path(a.reference)) if a.reference else None
    for photo in photos:
        case['real']=read_rgb(photo)
        plane=None
        if a.points:
            d=json.loads(Path(a.points).read_text()); H,info=manual_register(d['cad'],d['real']); plane=d['cad']
        else: H,info=auto_register(case)
        if H is not None and a.dino and matcher is None:
            from deep_features import DinoMatcher
            matcher=DinoMatcher()
        result=inspect(case,H,min_visible_pixels=a.min_visible,matcher=matcher,plane=plane,reference=reference)
        result['registration']=info; result['real_image']=str(photo)
        out=Path(a.out)/photo.stem if a.batch else Path(a.out)
        save_results(case,result,out)
        print(photo,info,result['counts'],'Saved:',out,flush=True)
if __name__=='__main__': main()
