"""Classical multi-detector registration with geometric checks."""
import cv2
import numpy as np

def register(case):
    def prepare(im):
        s=min(1.,1600/max(im.shape[:2])); im=cv2.resize(im,None,fx=s,fy=s)
        g=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
        return cv2.createCLAHE(2,(8,8)).apply(g),s
    a,sa=prepare(case['cad']); b,sb=prepare(case['real'])
    attempts=[]
    for name,det,norm in [('SIFT',cv2.SIFT_create(nfeatures=8000),cv2.NORM_L2),('ORB',cv2.ORB_create(nfeatures=8000),cv2.NORM_HAMMING)]:
        ka,da=det.detectAndCompute(a,None); kb,db=det.detectAndCompute(b,None)
        if da is None or db is None or len(db)<2: continue
        pairs=cv2.BFMatcher(norm).knnMatch(da,db,k=2)
        good=[m for pair in pairs if len(pair)==2 for m,n in [pair] if m.distance<.75*n.distance]
        info={'method':name,'matches':len(good),'valid':False}; attempts.append(info)
        if len(good)<12: continue
        src=np.float32([ka[m.queryIdx].pt for m in good]); dst=np.float32([kb[m.trainIdx].pt for m in good])
        h,mask=cv2.findHomography(src,dst,cv2.RANSAC,4.)
        if h is None or mask is None or not np.isfinite(h).all(): continue
        keep=mask.ravel().astype(bool); n=int(keep.sum()); info['inliers']=n
        if n<12 or n/len(good)<.4: continue
        coverage=cv2.contourArea(cv2.convexHull(src[keep]))/(a.shape[0]*a.shape[1]); info['coverage']=float(coverage)
        if coverage<.025: continue
        ah,aw=a.shape; bh,bw=b.shape
        q=cv2.perspectiveTransform(np.float32([[[0,0],[aw,0],[aw,ah],[0,ah]]]),h)[0]
        if not np.isfinite(q).all() or not cv2.isContourConvex(q): continue
        if not .08*bw*bh<abs(cv2.contourArea(q))<3*bw*bh: continue
        info['valid']=True
        return np.diag([1/sb,1/sb,1])@h@np.diag([sa,sa,1]),info
    return None,{'valid':False,'attempts':attempts,'reason':'No verified automatic transform; supply corresponding landmarks.'}
