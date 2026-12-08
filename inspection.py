"""CAD-guided visual inspection: explainable baseline, no training required.

Important: predicted statuses are heuristic and require validation against labelled examples.
Unobservable geometry is never silently labelled absent.
"""
from __future__ import annotations
import json
from pathlib import Path
import cv2
import numpy as np


def read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if bgr is None:
        raise FileNotFoundError(path)
    if bgr.ndim == 2:
        return cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)
    if bgr.shape[2] == 4:
        return cv2.cvtColor(bgr, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_case(folder: str | Path) -> dict:
    folder = Path(folder)
    jfiles = sorted(folder.glob('*.json'))
    if not jfiles:
        raise ValueError(f'No JSON mapping in {folder}')
    data = json.loads(jfiles[0].read_text(encoding='utf-8-sig'))
    if not isinstance(data, dict) or not data:
        raise ValueError('Expected JSON object: {mask_filename: [{Name, StencilValue, ...}]}')
    parts = next(iter(data.values()))
    if not isinstance(parts, list):
        raise ValueError('JSON parts list is missing')
    # Filenames in the mapping may not match the actual BMP filename (case2).
    mask_files = list(folder.glob('*.bmp')) + list(folder.glob('*Mask*.png'))
    if not mask_files:
        raise ValueError('No mask BMP or PNG found')
    mask_img = cv2.imread(str(mask_files[0]), cv2.IMREAD_UNCHANGED)
    if mask_img is None:
        raise ValueError('Failed to load mask image')
    # Critical: OpenCV uses BGR, while mask stencil IDs are in RGB red = BGR channel 2.
    if mask_img.ndim == 2:
        stencil = mask_img
    elif mask_img.shape[2] >= 3:
        channels = [mask_img[:, :, k] for k in range(3)]
        vals = {int(p['StencilValue']) for p in parts}
        stencil = max(channels, key=lambda c: sum(np.count_nonzero(c == v) for v in vals))
    else:
        raise ValueError('Unsupported mask format')
    cad_file = folder / 'FG_00.png'
    real_file = folder / 'BG_00.png'
    if not cad_file.exists() or not real_file.exists():
        raise ValueError('Expected FG_00.png (CAD), BG_00.png (real)')
    cad, real = read_rgb(cad_file), read_rgb(real_file)
    if stencil.shape != cad.shape[:2]:
        raise ValueError('CAD and mask resolutions are different')
    return {'cad': cad, 'real': real, 'stencil': stencil, 'parts': parts, 'folder': str(folder)}


def extract_regions(case: dict, min_visible_pixels: int = 70) -> list[dict]:
    mask = case['stencil']
    output = []
    for item in case['parts']:
        val = int(item['StencilValue'])
        binary = (mask == val).astype(np.uint8)
        total = int(binary.sum())
        out = {'name': str(item['Name']), 'value': val, 'visible_pixels': total,
               'testable': False, 'bbox': None, 'center': None, 'component_pixels': 0}
        if total < min_visible_pixels:
            output.append(out)
            continue
        # Small speckles or disconnected rendering artifacts must not yield image-sized boxes.
        n, lab, stats, centroids = cv2.connectedComponentsWithStats(binary, 8)
        if n <= 1:
            output.append(out)
            continue
        labels = np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1] + 1
        best = int(labels[0])
        area = int(stats[best, cv2.CC_STAT_AREA])
        if area < max(30, min_visible_pixels // 2):
            output.append(out)
            continue
        x, y, w, h, _ = stats[best].tolist()
        out.update(testable=True, bbox=(x,y,w,h), center=tuple(float(t) for t in centroids[best]),
                   component_pixels=area)
        output.append(out)
    return output


def auto_register(case):
    from registration import register
    return register(case)


def manual_register(cad_points: list, real_points: list):
    if len(cad_points) != 4 or len(real_points) != 4:
        raise ValueError('Provide precisely 4 corresponding CAD and real image points, in identical order.')
    src = np.float32(cad_points)
    dst = np.float32(real_points)
    if cv2.contourArea(src) < 1 or cv2.contourArea(dst) < 1:
        raise ValueError('Points must form nondegenerate quadrilaterals (ordered clockwise).')
    H = cv2.getPerspectiveTransform(src, dst)
    return H, {'method':'four-point manual','valid':True,'inliers':4}


def component_evidence(real: np.ndarray, binary: np.ndarray, part_name: str = "", component_pixels: int = 0, min_pixels=45) -> dict:
    """Fast domain-independent local appearance evidence (not calibrated probabilities)."""
    ys,xs=np.where(binary>0)
    if len(xs)<min_pixels:
        return {'edge_density':0.,'contrast':0.,'circle':0.,'score':0.,'reliable':False}
    h,w=real.shape[:2]
    x0,x1=max(0,int(xs.min())-12),min(w,int(xs.max())+13)
    y0,y1=max(0,int(ys.min())-12),min(h,int(ys.max())+13)
    roi=real[y0:y1,x0:x1]; mask=binary[y0:y1,x0:x1].astype(np.uint8)
    gray=cv2.cvtColor(roi,cv2.COLOR_RGB2GRAY)
    # Use mask interior, not surrounding background that can cause false positives.
    mask=cv2.dilate(mask,np.ones((5,5),np.uint8),iterations=1)
    gray=cv2.GaussianBlur(gray,(5,5),0)
    edges=cv2.Canny(gray,55,135)
    edge_density=float((edges[mask>0]>0).mean()) if np.any(mask) else 0.
    local=np.array(gray[mask>0],dtype=float)
    contrast=float(np.std(local)) / 60 if len(local) else 0.
    # Edge/texture alone can mistake printed background for real components.
    score=float(np.clip(.7*min(edge_density/.15,1)+.3*min(contrast,1),0,1))
    # Contrast with immediate exterior ring helps on large, flat, low-texture metal bodies.
    # This is a heuristic cue, NOT robust semantic object recognition.
    pad=21
    dil=cv2.dilate(mask,np.ones((pad,pad),np.uint8))
    border=(dil>0)&(mask==0)
    inside_mean=roi[mask>0].astype(float).mean(axis=0)
    outside=roi[border].astype(float)
    boundary_contrast=float(np.linalg.norm(inside_mean-outside.mean(axis=0))) if len(outside) else 0.
    if component_pixels >= 50000:
        score=max(score, .62*min(boundary_contrast/26.,1.))
    # When a fastener is shown face-on, its center should have a distinctive
    # highlight/texture compared with the surrounding plate. Dark holes tend
    # to show the opposite response. Side-on bolts and occlusions are not comparable.
    signed_center_contrast=None
    if 'bolt' in part_name.lower() and 'm8' in part_name.lower():
        bx,by,bw,bh=cv2.boundingRect(binary)
        if bw>20 and bh>20 and .5<bw/max(bh,1)<2.0:
            cx,cy=int(np.median(xs)),int(np.median(ys))
            rad=max(12,int(min(bw,bh)*.24))
            ya,yb=max(0,cy-2*rad),min(h,cy+2*rad)
            xa,xb=max(0,cx-2*rad),min(w,cx+2*rad)
            g=cv2.cvtColor(real[ya:yb,xa:xb],cv2.COLOR_RGB2GRAY)
            yy,xx=np.ogrid[ya:yb,xa:xb];rr=(xx-cx)**2+(yy-cy)**2
            v1=g[rr<(.65*rad)**2];v2=g[(rr>rad**2)&(rr<(1.75*rad)**2)]
            if len(v1) and len(v2):
                signed_center_contrast=float(v1.mean()-v2.mean())
                if signed_center_contrast>=7:
                    score=max(score,.65)
                elif signed_center_contrast<=-5:
                    score=min(score,.10)
    return {'edge_density':round(edge_density,4),'contrast':round(contrast,4),
            'boundary_contrast':round(boundary_contrast,3),
            'signed_center_contrast':None if signed_center_contrast is None else round(signed_center_contrast,3),
            'score':round(score,4),'reliable':len(xs)>min_pixels}


def inspect(case: dict, H: np.ndarray | None, present_threshold=.53,
            absent_threshold=.18, min_visible_pixels=70, force_binary=False, matcher=None, plane=None, reference=None) -> dict:
    cad, real = case['cad'], case['real']
    rh,rw=real.shape[:2]
    regions=extract_regions(case,min_visible_pixels=min_visible_pixels)
    output=[]
    for part in regions:
        record={**part,'status':'NOT_VISIBLE_IN_CAD','score':None,'notes':''}
        if not part['testable']:
            record['notes']='No sufficiently continuous pixels for this part in this CAD view'
            output.append(record);continue
        if H is None:
            record['status']='NEEDS_ALIGNMENT'
            record['notes']='Cannot make missing-part claims without reliable CAD-to-real registration'
            output.append(record);continue
        if plane is not None and cv2.pointPolygonTest(np.float32(plane), tuple(part['center']), False)<0:
            record['status']='UNCERTAIN'; record['notes']='Outside calibrated plane; another view required'
            output.append(record);continue
        src_mask=(case['stencil']==part['value']).astype(np.uint8)
        # Keep the largest connected visible region, not distant noise or hidden fragments.
        n,cc,stats,_=cv2.connectedComponentsWithStats(src_mask,8)
        best=1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
        src_mask=(cc==best).astype(np.uint8)
        warped=cv2.warpPerspective(src_mask,H,(rw,rh),flags=cv2.INTER_NEAREST)
        evidence=component_evidence(real,warped,part_name=part['name'],component_pixels=part['component_pixels'])
        record.update(evidence)
        score=evidence['score']
        name=part['name'].lower()
        # Face-on bolts: metal head texture versus relatively smooth empty hole.
        # Provisional thresholds derived from visual development examples, not held-out evaluation.
        if 'bolts_m8' in name and evidence['reliable']:
            score=float(np.clip((evidence['contrast']-.15)/.40,0,1))
        if 'cover' in name and part['component_pixels']>50000 and evidence['reliable']:
            score=max(score,.6*min(evidence.get('boundary_contrast',0)/7,1))
        if reference is not None and reference.shape==real.shape and evidence['reliable'] and ('washer' in name or 'hex nut' in name):
            # Known-good photo, same camera geometry. Compare only projected component pixels.
            m=warped>0
            delta=float(np.abs(real[m].astype(np.float32)-reference[m].astype(np.float32)).mean())
            base=component_evidence(reference,warped,part_name=part['name'],component_pixels=part['component_pixels'])
            ratio=evidence['contrast']/max(base['contrast'],.001)
            record['reference_mae']=round(delta,4); record['reference_texture_ratio']=round(ratio,4)
            if delta<2 and base['contrast']>.05: score=.85
            elif ratio<.22 and evidence['contrast']<.06: score=.08
            else: score=.35
        record['score']=round(score,4)
        if matcher is not None and evidence['reliable']:
            similarity=matcher.similarity(cad,real,src_mask,warped)
            record['dino_similarity']=similarity
            if similarity is not None:
                # Experimental conservative agreement gate; no calibrated fusion.
                if (score>=present_threshold and similarity<.45) or (score<=absent_threshold and similarity>.75):
                    record['status']='UNCERTAIN';record['notes']='Geometry and DINOv2 evidence disagree'
                    nz=cv2.findNonZero(warped)
                    if nz is not None: record['real_bbox']=list(cv2.boundingRect(nz))
                    output.append(record);continue
        if not evidence['reliable']:
            record['status']='UNCERTAIN';record['notes']='Projected region too small or outside the photo'
        elif score>=present_threshold:
            record['status']='PRESENT';record['notes']='Sufficient appearance evidence (heuristic)'
        elif score<=absent_threshold:
            record['status']='ABSENT';record['notes']='Low local evidence; requires human confirmation'
        else:
            record['status']='ABSENT' if force_binary else 'UNCERTAIN'
            record['notes']='Ambiguous evidence; manual verification recommended'
        nz=cv2.findNonZero(warped)
        if nz is not None:
            x,y,w,h=cv2.boundingRect(nz);record['real_bbox']=[x,y,w,h]
        output.append(record)
    return {'parts':output,'alignment':H.tolist() if H is not None else None,
            'counts':{k:sum(p['status']==k for p in output) for k in
                ['PRESENT','ABSENT','UNCERTAIN','NOT_VISIBLE_IN_CAD','NEEDS_ALIGNMENT']}}


def annotate(case: dict, result: dict):
    cad=case['cad'].copy(); real=case['real'].copy()
    color={'PRESENT':(24,190,80),'ABSENT':(235,52,52),'UNCERTAIN':(240,180,35),
           'NOT_VISIBLE_IN_CAD':(160,160,160),'NEEDS_ALIGNMENT':(160,160,160)}
    H=np.array(result['alignment']) if result['alignment'] is not None else None
    overlay_cad=cad.copy();overlay_real=real.copy()
    for part in result['parts']:
        if not part['testable']:continue
        c=color[part['status']]
        src_mask=(case['stencil']==part['value']).astype('uint8')
        n, lab, stats, _=cv2.connectedComponentsWithStats(src_mask,8)
        if n<2:continue
        best=1+np.argmax(stats[1:,cv2.CC_STAT_AREA]); src_mask=(lab==best).astype('uint8')
        # color actual CAD region
        overlay_cad[src_mask>0]=np.array(c,dtype=np.uint8)
        if H is not None and 'real_bbox' in part:
            warped=cv2.warpPerspective(src_mask,H,(real.shape[1],real.shape[0]),flags=cv2.INTER_NEAREST)
            overlay_real[warped>0]=np.array(c,dtype=np.uint8)
    cad=cv2.addWeighted(cad,.72,overlay_cad,.28,0)
    real=cv2.addWeighted(real,.77,overlay_real,.23,0)
    for part in result['parts']:
        if not part['testable']:continue
        c=color[part['status']]
        x,y,w,h=part['bbox'];
        cv2.rectangle(cad,(x,y),(x+w,y+h),c,max(2,int(cad.shape[1]/850)))
        cv2.putText(cad,str(part['value']),(x,max(16,y-4)),cv2.FONT_HERSHEY_SIMPLEX,max(.45,cad.shape[1]/4000),c,2)
        if H is not None and 'real_bbox' in part:
            x,y,w,h=part['real_bbox']
            cv2.rectangle(real,(x,y),(x+w,y+h),c,max(2,int(real.shape[1]/850)))
            cv2.putText(real,str(part['value']),(x,max(16,y-4)),cv2.FONT_HERSHEY_SIMPLEX,max(.45,real.shape[1]/4000),c,2)
    return cad, real


def save_results(case:dict, result:dict, output_dir: str|Path):
    import csv
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    payload=result
    (out/'inspection.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
    cols=['name','value','visible_pixels','component_pixels','status','score','edge_density','contrast','boundary_contrast','signed_center_contrast','dino_similarity','reference_mae','reference_texture_ratio','notes']
    with open(out/'inspection.csv','w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');writer.writeheader();writer.writerows(result['parts'])
    ac,ar=annotate(case,result)
    cv2.imwrite(str(out/'annotated_cad.png'),cv2.cvtColor(ac,cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out/'annotated_real.png'),cv2.cvtColor(ar,cv2.COLOR_RGB2BGR))
    return out
