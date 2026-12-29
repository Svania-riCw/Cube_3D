"""Find a well-covered pair of Cendere views for the film's epipolar geometry cut."""
from itertools import combinations
from pathlib import Path
import json
import cv2
import numpy as np

cv2.setNumThreads(2)
cv2.setRNGSeed(26)
sift = cv2.SIFT_create(nfeatures=4800)
matcher = cv2.BFMatcher()
images = []
for i in range(6):
    im = cv2.imread(f'journey/data/view{i}.jpg', cv2.IMREAD_GRAYSCALE)
    h, w = im.shape
    im = cv2.resize(im, (1200, round(h*1200/w)), interpolation=cv2.INTER_AREA)
    pts, desc = sift.detectAndCompute(im, None)
    images.append((np.float32([p.pt for p in pts]), desc, im.shape[::-1]))

best = None
for i, j in combinations(range(6), 2):
    left, right = images[i], images[j]
    pairs = [(m.queryIdx,m.trainIdx) for m,n in matcher.knnMatch(left[1],right[1],k=2) if m.distance<.72*n.distance]
    if len(pairs)<10: continue
    a,b = [side[0][idx] for side,idx in zip((left,right), np.array(pairs).T)]
    F, mask = cv2.findFundamentalMat(a,b,cv2.FM_RANSAC,1.5,.999,6000)
    if F is None or F.shape!=(3,3): continue
    valid = mask.ravel().astype(bool)
    candidates = np.column_stack((a[valid]/left[2], b[valid]/right[2]))
    selected = []
    for v in candidates:
        if np.min(v)<.03 or np.max(v)>.97: continue
        if all(min(np.linalg.norm(v[:2]-q[:2]),np.linalg.norm(v[2:]-q[2:]))>.034 for q in selected):
            selected.append(v)
        if len(selected)==22: break
    score = len(candidates),len(selected)
    print(i,j,len(pairs),score)
    if best is None or best[0]<score:
        best = score,dict(views=[i,j],matches=len(pairs),inliers=len(candidates),points=np.round(selected,6).tolist())
assert best and best[0][1]>=8
Path(__file__).with_name('correspondences.json').write_text(json.dumps(best[1],indent=1)+'\n')
